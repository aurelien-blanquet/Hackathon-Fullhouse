#!/usr/bin/env bash
# Build the Chipzen upload image WITHOUT pulling any base image from a registry.
#
# Assembles a minimal root filesystem from this machine's Python 3.12 (x86_64, glibc),
# installs numpy + chipzen-bot from PyPI into it, compiles the bot with Cython (no .py
# source in the image), then `docker import`s it with the settings Chipzen requires
# (non-root USER, ENTRYPOINT, no setuid files) and exports the upload tarball.
#
#   bash tools/build_chipzen_image.sh            -> dist/poker-dl-v2.tar.gz
#
# If you can pull from Docker Hub, chipzen/Dockerfile does the same job the usual way.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/chipzen"
IMG="${IMG:-poker-dl:v2}"
OUT="${OUT:-$ROOT/dist/poker-dl-v2.tar.gz}"
WORK="$(mktemp -d)"
RFS="$WORK/rootfs"
PY=/usr/bin/python3.12
mkdir -p "$RFS"/{bot/site,bot/data,tmp,etc,etc/ssl/certs,usr/bin}
chmod 1777 "$RFS/tmp"

echo "== 1. Python packages (PyPI wheels only)"
"$PY" -m venv "$WORK/venv" >/dev/null
"$WORK/venv/bin/pip" install -q --disable-pip-version-check --only-binary=:all: \
    --target "$RFS/bot/site" -r "$SRC/requirements.txt"
"$WORK/venv/bin/pip" download -q --disable-pip-version-check --no-deps --only-binary=:all: certifi -d "$WORK/certifi"
unzip -q -o "$WORK"/certifi/certifi-*.whl 'certifi/cacert.pem' -d "$WORK/certifi"
cp "$WORK/certifi/certifi/cacert.pem" "$RFS/etc/ssl/certs/ca-certificates.crt"
find "$RFS/bot/site" -type d \( -name tests -o -name __pycache__ \) -prune -exec rm -rf {} +
rm -rf "$RFS"/bot/site/bin

echo "== 2. Compile the bot with Cython (IP protection: no readable source in the image)"
"$WORK/venv/bin/pip" install -q --disable-pip-version-check "cython==3.0.*" "setuptools>=68"
mkdir -p "$WORK/build"
cp "$SRC/bot.py" "$SRC/pokercore.py" "$WORK/build/"
( cd "$WORK/build" && "$WORK/venv/bin/cythonize" -q -3 -i bot.py pokercore.py >/dev/null )
cp "$WORK"/build/*.so "$RFS/bot/"
cp "$SRC"/data/*.npz "$RFS/bot/data/"

echo "== 3. Python runtime + standard library"
cp "$PY" "$RFS/usr/bin/python3.12"
ln -s python3.12 "$RFS/usr/bin/python3"
ln -s python3.12 "$RFS/usr/bin/python"
mkdir -p "$RFS/usr/lib"
"$PY" - "$RFS" <<'PYEOF'
import shutil, sys
skip = shutil.ignore_patterns("test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3",
                              "pydoc_data", "config-3.12-*", "site-packages", "dist-packages", "venv")
shutil.copytree("/usr/lib/python3.12", sys.argv[1] + "/usr/lib/python3.12", ignore=skip, symlinks=False)
PYEOF

echo "== 4. Shared libraries (ldd of python + every extension module)"
"$PY" - "$RFS" <<'PYEOF'
import os, shutil, subprocess, sys
rfs = sys.argv[1]
objs = ["/usr/bin/python3.12"]
for base in (os.path.join(rfs, "usr/lib/python3.12/lib-dynload"), os.path.join(rfs, "bot")):
    for d, _, fs in os.walk(base):
        objs += [os.path.join(d, f) for f in fs if ".so" in f]
need = {"/lib64/ld-linux-x86-64.so.2"}
for o in objs:
    out = subprocess.run(["ldd", o], capture_output=True, text=True).stdout
    for line in out.splitlines():
        parts = line.split()
        if "=>" in parts and len(parts) >= 3 and parts[2].startswith("/"):
            if not parts[2].startswith(rfs):
                need.add(parts[2])
        elif parts and parts[0].startswith("/"):
            need.add(parts[0])
for lib in sorted(need):
    dst = os.path.join(rfs, lib.lstrip("/"))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(os.path.realpath(lib), dst)
dirs = sorted({os.path.dirname(l) for l in need})
open(os.path.join(os.path.dirname(rfs), "libdirs"), "w").write(":".join(dirs))
print(f"   {len(need)} shared libraries copied, from {dirs}")
PYEOF
LIBDIRS="$(cat "$WORK/libdirs")"

echo "== 5. Users, permissions, precompiled bytecode"
cat > "$RFS/etc/passwd" <<'EOF'
root:x:0:0:root:/root:/usr/sbin/nologin
bot:x:10001:10001:bot:/bot:/usr/sbin/nologin
EOF
cat > "$RFS/etc/group" <<'EOF'
root:x:0:
bot:x:10001:
EOF
echo "hosts: files dns" > "$RFS/etc/nsswitch.conf"
cp /etc/os-release "$RFS/etc/os-release" 2>/dev/null || true      # lets scanners identify the base OS
"$PY" -m compileall -q -j 0 "$RFS/bot/site" >/dev/null || true
chmod -R a+rX "$RFS"
chmod 1777 "$RFS/tmp"
if find "$RFS" -xdev -perm /6000 -type f | grep -q .; then
    echo "setuid/setgid files found"; exit 1
fi

echo "== 6. docker import"
tar --numeric-owner --owner=0 --group=0 -C "$RFS" -c . | docker import \
    --change 'USER 10001' \
    --change 'WORKDIR /bot' \
    --change "ENV LD_LIBRARY_PATH=$LIBDIRS" \
    --change 'ENV PATH=/usr/bin PYTHONPATH=/bot:/bot/site PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 BOT_DATA_DIR=/bot/data HOME=/tmp TMPDIR=/tmp SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1' \
    --change 'ENTRYPOINT ["/usr/bin/python3.12", "-u", "-c", "from bot import main; main()"]' \
    - "$IMG" >/dev/null
echo "   image $IMG: $(docker image inspect "$IMG" --format '{{.Size}}' | awk '{printf "%.0f MB", $1/1e6}')"

echo "== 7. docker save | gzip"
mkdir -p "$(dirname "$OUT")"
docker save "$IMG" | gzip -9 > "$OUT"
echo "   $OUT: $(du -h "$OUT" | cut -f1)"
rm -rf "$WORK"
