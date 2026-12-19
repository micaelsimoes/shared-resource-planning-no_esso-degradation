#!/bin/bash
# W-v8g: sequential, attached regenerations (zero solves) with the W-v8g writers; each job's stdout and stderr captured
set -u
cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation
P=/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python
S=/private/tmp/claude-501/s/455958068561/scratchpad/w8g/rg
L=$S/logs; mkdir -p $L
run() { name=$1; shift; echo "== $name: $*"; "$@" > $L/$name.stdout.log 2> $L/$name.stderr.log; echo "   rc=$?"; }
for N in 2 3 4 5 6 7; do run gen_v$N $P -u manuscript_review/gen_supplement.py --out-dir $S/v$N --regenerate-version $N; done
run gen_draft1 $P -u manuscript_review/gen_supplement.py --v8-draft --out-dir $S/draft1
run gen_draft2 $P -u manuscript_review/gen_supplement.py --v8-draft-at 31667b4 --out-dir $S/draft2
run gen_draft3 $P -u manuscript_review/gen_supplement.py --v8-draft-at 31667b4 --v8-rev 3 --out-dir $S/draft3
run gen_draft4 $P -u manuscript_review/gen_supplement.py --v8-draft-at 31667b4 --v8-rev 4 --out-dir $S/draft4
run results_v2 $P -u manuscript_review/supp6_results.py --out $S/parts/results_v2 --compile-test $S/parts/ct_v2
run results_v3 $P -u manuscript_review/supp6_results.py --numbered-locations-at 6ecb61b --out $S/parts/results_v3 --compile-test $S/parts/ct_v3
run results_v4 $P -u manuscript_review/supp6_results.py --v8-at 0094530 --out $S/parts/results_v4 --compile-test $S/parts/ct_v4
run results_v5 $P -u manuscript_review/supp6_results.py --v8-at 31667b4 --out $S/parts/results_v5 --compile-test $S/parts/ct_v5
run results_v6 $P -u manuscript_review/supp6_results.py --v8-at 31667b4 --v8-rev 3 --out $S/parts/results_v6 --compile-test $S/parts/ct_v6
run results_v7 $P -u manuscript_review/supp6_results.py --v8-at 31667b4 --v8-rev 4 --out $S/parts/results_v7 --compile-test $S/parts/ct_v7
for N in 2 3 4 5; do mkdir -p $S/verify_v$N; run verify_v$N $P -u manuscript_review/verify_supplement.py --supplement-dir manuscript_review/supplement_v$N --out-dir $S/verify_v$N; done
mkdir -p $S/verify_v8_draft1 $S/verify_v8_draft2 $S/verify_v8_draft3 $S/verify_v8_draft4
run verify_v8_draft1 $P -u manuscript_review/verify_supplement.py --v8-draft --out-dir $S/verify_v8_draft1
run verify_v8_draft2 $P -u manuscript_review/verify_supplement.py --v8-draft2 --out-dir $S/verify_v8_draft2
run verify_v8_draft3 $P -u manuscript_review/verify_supplement.py --v8-draft3 --out-dir $S/verify_v8_draft3
run verify_v8_draft4 $P -u manuscript_review/verify_supplement.py --v8-draft4 --out-dir $S/verify_v8_draft4
echo done
