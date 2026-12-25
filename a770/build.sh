#!/bin/bash
# build.sh [engine|vision|all]: build the engine and the picture reader for an Intel Arc A770 (Linux, oneAPI 2026.1).
#
#   Native:     source /opt/intel/oneapi/setvars.sh && a770/build.sh
#   Container:  docker build --pull -t strata-sycl-dev engine/sycl/tools       (once, about 13 GB)
#               docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:$PWD" -w "$PWD" strata-sycl-dev \
#                 "source /opt/intel/oneapi/setvars.sh >/dev/null; a770/build.sh"
#
# It also copies the oneAPI runtime libraries both programs need to build-a770/lib, so they run without oneAPI on the host.
# JOBS sets the parallel compile jobs (default 2: single kernel files need up to about 3 GB of RAM each).
set -euo pipefail
cd "$(dirname "$0")/.."
what=${1:-all}; jobs=${JOBS:-2}
command -v icpx >/dev/null || { echo "icpx not found: source /opt/intel/oneapi/setvars.sh first"; exit 1; }
icpx --version | head -1   # tested with 2026.1.0 (2026.1.0.20260617)
icpx --version | head -1 | grep -q ' 2026\.1\.' || echo "WARNING: only tested with oneAPI 2026.1"
opts=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx)
if [ "$what" != vision ]; then
  cmake -S engine/sycl -B build-a770 "${opts[@]}" -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=64   # windows above 8 rows (STRATA_A770_SPEC_CAP) need 16 or more
  ninja -C build-a770 -j "$jobs" strata
fi
if [ "$what" != engine ]; then
  cmake -S terminal/tools/vision -B build-a770-vision "${opts[@]}" -DSTRATA_VISION_SYCL=ON -DSTRATA_PORTABLE=OFF
  ninja -C build-a770-vision -j "$jobs" strata-vision-sycl
fi
# The libraries the programs name, and the Unified Runtime adapters libsycl opens by itself.
mkdir -p build-a770/lib
for p in build-a770/strata build-a770-vision/bin/strata-vision-sycl; do
  [ -e "$p" ] || continue
  ldd "$p" | awk '$3 ~ /\/oneapi\// {print $3}' | while read -r l; do cp -Lu "$l" build-a770/lib/; done
done
ur=$(dirname "$(ldd build-a770/lib/libsycl.so.* | awk '/libur_loader/ {print $3}')")
cp -Lu "$ur"/libur_adapter_level_zero*.so.0 "$ur"/libur_adapter_opencl.so.0 build-a770/lib/
for l in build-a770/lib/*.so*; do ldd "$l" 2>/dev/null | awk '$3 ~ /\/oneapi\// {print $3}'; done | sort -u | while read -r l; do cp -Lu "$l" build-a770/lib/; done
ls -l build-a770/strata build-a770-vision/bin/strata-vision-sycl 2>/dev/null || true
