#!/bin/sh
# Starts the picture reader without the engine's register setting and caches: IGC_TotalGRFNum=256 makes the reader slower (6.7 instead of 6.4 s warm-up).
unset IGC_TotalGRFNum NEO_CACHE_DIR SYCL_CACHE_DIR
exec "$(dirname "$(readlink -f "$0")")/../build-a770-vision/bin/strata-vision-sycl" "$@"
