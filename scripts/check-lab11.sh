#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
scan=tests/test_lru2_scan.cpp
export TMPDIR
TMPDIR=$(mktemp -d "$root/.lab11-build.XXXXXXXX")
trap 'rm -f -- "$TMPDIR/old" "$TMPDIR/scan" "$TMPDIR/allocator.o" "$TMPDIR/eviction.o"; rmdir "$TMPDIR"' EXIT
ulimit -c 0
flags=(-std=c++17 -Wall -Wextra -fmax-errors=4 -Icsrc)
echo '[1/3] Compile C++17'
g++ "${flags[@]}" -c csrc/eviction.cpp -o "$TMPDIR/eviction.o"
g++ "${flags[@]}" -c csrc/block_allocator.cpp -o "$TMPDIR/allocator.o"
objs=("$TMPDIR/allocator.o" "$TMPDIR/eviction.o")
g++ "${flags[@]}" tests/test_eviction.cpp "${objs[@]}" -o "$TMPDIR/old"
g++ "${flags[@]}" "$scan" "${objs[@]}" -o "$TMPDIR/scan"
rc=0
echo '[2/3] tests/test_eviction.cpp'
"$TMPDIR/old" || rc=1
echo "[3/3] $scan"
"$TMPDIR/scan" || rc=1
if (( rc )); then echo 'FAIL'; exit 1; fi
echo 'PASS: both eviction test executables passed'