#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -P "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON:-python3}
export TMPDIR
TMPDIR=$(mktemp -d "$PWD/.lab12.XXXXXXXX")
trap 'rm -f -- "$TMPDIR"/kv_cache_runtime_py*.so; rmdir "$TMPDIR"' EXIT
ulimit -c 0
inc=$("$py" -c 'import sysconfig; print(sysconfig.get_path("include"))')
bind=$("$py" -c 'import importlib.util as u, pathlib; print(u.find_spec("pybind11").submodule_search_locations[0]+"/include" if u.find_spec("pybind11") else str(pathlib.Path(u.find_spec("torch").origin).parent/"include"))')
suffix=$("$py" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
g++ -include Python.h -std=c++17 -shared -fPIC -I"$inc" -I"$bind" -Icsrc csrc/{bindings,block_allocator,block_prefix_trie,eviction}.cpp -o "$TMPDIR/kv_cache_runtime_py$suffix"
"$py" -B tests/test_touch_path.py "$TMPDIR" "$@"
if [[ " $* " == *" --lifecycle "* ]]; then
  echo '--- lifecycle ---'
  "$py" -B tests/test_lifecycle.py "$TMPDIR"
fi
if [[ " $* " == *" --serial "* ]]; then
  for capacity in 6 7 8; do
    echo "capacity=$capacity"
    "$py" -B benchmarks/day4_serial.py "$TMPDIR" "$capacity"
  done
fi
