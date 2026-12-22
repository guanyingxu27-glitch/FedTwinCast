#!/bin/bash
# Python environment must contain gmpy2 wheels or provide system GMP via pkg-config.
set -euo pipefail
cd /root/tmc190
gdir="$(python -c 'import gmpy2,pathlib; print(pathlib.Path(gmpy2.__file__).parent)')"
out=conv360/aux/exact_review.so
args=()
if [[ -f "$gdir/gmp.h" ]]; then
  args+=("-I$gdir")
  if compgen -G "$gdir/../gmpy2.libs/libgmp-*.so.*" >/dev/null; then
    args+=("$gdir"/../gmpy2.libs/libgmp-*.so.* "-Wl,-rpath,$gdir/../gmpy2.libs")
  else args+=("-lgmp"); fi
else args+=("-lgmp"); fi
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared conv360/scripts/review_exact.cc "${args[@]}" -o "$out.stage"
mv "$out.stage" "$out"
sha256sum "$out" conv360/scripts/review_exact.cc
