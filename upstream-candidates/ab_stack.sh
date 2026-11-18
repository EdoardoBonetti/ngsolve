#!/bin/bash
# ab_stack: A/B of a stack update on the Mac: old = ~/Applications/ngsuite/install-dev (the fork before the
# merge), new = /Applications/Netgen.app. bench_stack_ab.py per size (old then new, interleaved),
# then tests_ab.py and the tests of the merge on both, with the test files of the current tree.
# Run:  ./ab_stack.sh "1 2 3 4" 2>&1 | tee results/ab_stack.log   (log stays local: saferun prints the host) ; python3 compare_stack_ab.py
set -u
cd "$(dirname "$0")"
SIZES=${1:-"0 1 2"}
OLD="$HOME/Applications/ngsuite/install-dev"
old() { env NGS_VARIANT=old PYTHONPATH="$OLD/Contents/Resources/lib/python3.13/site-packages" \
            NETGENDIR="$OLD/Contents/MacOS" DYLD_LIBRARY_PATH="$OLD/Contents/MacOS" \
            NGSJIT_CACHE_DIR="$HOME/.cache/ngsjit-ab-old" "$@"; }
new() { env NGS_VARIANT=new NGSJIT_CACHE_DIR="$HOME/.cache/ngsjit-ab-new" "$@"; }
for V in old new; do echo "=== $V: $($V python3 -c 'import ngsolve; print(ngsolve.__version__)')"; done
for n in $SIZES; do
  for V in old new; do
    echo "=== bench nref=$n $V"
    $V env MEMCAP=16G CORES=8 saferun python3 bench_stack_ab.py --nref $n --threads 8 | tail -2
  done
done
SRC="$(cd .. && pwd)"
for V in old new; do
  echo "=== tests_ab $V"
  $V env NGS_TESTS_SRC="$SRC" python3 tests_ab.py | tail -40
  echo "=== merge tests $V"
  (cd "$SRC/tests/pytest" && $V python3 -m pytest -q -p no:cacheprovider test_prolongation_levels.py \
     test_block_forward_substitution.py test_matfree_constd.py test_occ_deep_bisection.py test_fuzz_la.py 2>&1 | tail -8)
done
