#!/bin/bash
# W-v9a E4: sequential, attached regenerations (zero solves) with the W-v9a writers (96dcc55d); each job's stdout and
# stderr captured. Copied from manuscript_review/supplement_v8_final_evidence/regen/run_regens.sh (W-v8g): the v8 FINAL
# is now regenerated (--v8-final-at b5e6550 into scratch); the results parts results_v2..v7 are not regenerated
# (supp6_results.py unchanged since W-v8g); the inputs parts are not regenerated (supp6_inputs.py changed only by
# additions behind --v9-draft1, and a regeneration would re-run production's scenario read); verifiers of v2-v5, v8
# drafts 1-4 and the v8 final, into scratch.
set -u
cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation
P=/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python
S=/private/tmp/claude-501/s/455958068561/scratchpad/w_v9a/rg
L=$S/logs; mkdir -p $L
run() { name=$1; shift; echo "== $name: $*"; "$@" > $L/$name.stdout.log 2> $L/$name.stderr.log; echo "   rc=$?"; }
for N in 2 3 4 5 6 7; do run gen_v$N $P -u manuscript_review/gen_supplement.py --out-dir $S/v$N --regenerate-version $N; done
run gen_draft1 $P -u manuscript_review/gen_supplement.py --v8-draft --out-dir $S/draft1
run gen_draft2 $P -u manuscript_review/gen_supplement.py --v8-draft-at 31667b4 --out-dir $S/draft2
run gen_draft3 $P -u manuscript_review/gen_supplement.py --v8-draft-at 31667b4 --v8-rev 3 --out-dir $S/draft3
run gen_draft4 $P -u manuscript_review/gen_supplement.py --v8-draft-at 31667b4 --v8-rev 4 --out-dir $S/draft4
run gen_v8_final $P -u manuscript_review/gen_supplement.py --v8-final-at b5e6550 --out-dir $S/v8
for N in 2 3 4 5; do mkdir -p $S/verify_v$N; run verify_v$N $P -u manuscript_review/verify_supplement.py --supplement-dir manuscript_review/supplement_v$N --out-dir $S/verify_v$N; done
mkdir -p $S/verify_v8_draft1 $S/verify_v8_draft2 $S/verify_v8_draft3 $S/verify_v8_draft4 $S/verify_v8_final
run verify_v8_draft1 $P -u manuscript_review/verify_supplement.py --v8-draft --out-dir $S/verify_v8_draft1
run verify_v8_draft2 $P -u manuscript_review/verify_supplement.py --v8-draft2 --out-dir $S/verify_v8_draft2
run verify_v8_draft3 $P -u manuscript_review/verify_supplement.py --v8-draft3 --out-dir $S/verify_v8_draft3
run verify_v8_draft4 $P -u manuscript_review/verify_supplement.py --v8-draft4 --out-dir $S/verify_v8_draft4
run verify_v8_final $P -u manuscript_review/verify_supplement.py --v8-final --out-dir $S/verify_v8_final
echo done
