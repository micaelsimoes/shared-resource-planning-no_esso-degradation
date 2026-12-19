#!/bin/bash
# W-v9d: sequential, attached regenerations and reproductions (zero solves) with the W-v9d writers (committed ab3d4667);
# each job's stdout and stderr captured. Canonical (default) Tectonic cache except the W-v9b revision-1 reproduction,
# which uses W-v9e's scratch copy of W-v9b's cache (\texttt needs lmmono10, absent from the canonical cache).
# Adapted from supplement_v9_draft2r4_evidence/tools/run_regens.sh (W-v9h): new scratch root; revision 4 (part + draft)
# reproduced against the committed revision 4 (its verifier is run separately, rev4_reverify/); the draft-3 determinism
# rebuild is run separately (determinism/).
set -u
unset TECTONIC_CACHE_DIR
cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation
P=/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python
S=/private/tmp/claude-501/s/455958068561/scratchpad/w_v9d/rg
L=$S/logs; mkdir -p $L
run() { name=$1; shift; echo "== $name: $*"; "$@" > $L/$name.stdout.log 2> $L/$name.stderr.log; echo "   rc=$?"; }
for N in 2 3 4 5 6 7; do run gen_v$N $P -u manuscript_review/gen_supplement.py --out-dir $S/v$N --regenerate-version $N; done
run gen_draft1 $P -u manuscript_review/gen_supplement.py --v8-draft --out-dir $S/draft1
run gen_draft2 $P -u manuscript_review/gen_supplement.py --v8-draft-at 31667b4 --out-dir $S/draft2
run gen_draft3 $P -u manuscript_review/gen_supplement.py --v8-draft-at 31667b4 --v8-rev 3 --out-dir $S/draft3
run gen_draft4 $P -u manuscript_review/gen_supplement.py --v8-draft-at 31667b4 --v8-rev 4 --out-dir $S/draft4
run gen_v8_final $P -u manuscript_review/gen_supplement.py --v8-final-at b5e6550 --out-dir $S/v8
run gen_v9_draft1 $P -u manuscript_review/gen_supplement.py --v9-draft1-at 43f4a56 --out-dir $S/v9d1
mkdir -p $S/verify_v9_draft1 $S/verify_v8_final
run verify_v9_draft1 $P -u manuscript_review/verify_supplement.py --v9-draft1 --out-dir $S/verify_v9_draft1
run verify_v8_final $P -u manuscript_review/verify_supplement.py --v8-final --out-dir $S/verify_v8_final
# W-v9b revision 1 (proposal map and wording) reproduced: results part + draft in scratch, W-v9b's cache (scratch copy)
run supp6_rev1 $P -u manuscript_review/supp6_results.py --v9-draft2 --v9-draft2-rev 1 --locmap manuscript_review/supplement_v9_build/s12_location_map_draft2_proposal.csv --out $S/results_rev1
export TECTONIC_CACHE_DIR=/private/tmp/claude-501/s/455958068561/scratchpad/w_v9e/tectonic_cache_lmtt_copy
run gen_rev1 $P -u manuscript_review/gen_supplement.py --v9-draft2-at 43f4a56 --v9-draft2-rev 1 --out-dir $S/draft2_rev1 --results-part $S/results_rev1
unset TECTONIC_CACHE_DIR
mkdir -p $S/verify_rev1
run verify_rev1 $P -u manuscript_review/verify_supplement.py --v9-draft2 --v9-draft2-rev 1 --supplement-dir $S/draft2_rev1 --out-dir $S/verify_rev1
# revision 2 (committed 5da4f451 / 324fc6ec) reproduced: results part + draft in scratch; its verifier on the committed
# draft (result into scratch)
run supp6_rev2 $P -u manuscript_review/supp6_results.py --v9-draft2 --v9-draft2-rev 2 --out $S/results_rev2
run gen_rev2 $P -u manuscript_review/gen_supplement.py --v9-draft2-at 43f4a56 --v9-draft2-rev 2 --out-dir $S/draft2_rev2 --results-part $S/results_rev2
mkdir -p $S/verify_rev2
run verify_rev2 $P -u manuscript_review/verify_supplement.py --v9-draft2 --v9-draft2-rev 2 --out-dir $S/verify_rev2
# revision 3 (committed 7f2c1036 / 20102740) reproduced: results part + draft in scratch; its verifier on the committed
# draft (result and evidence tables into scratch)
run supp6_rev3 $P -u manuscript_review/supp6_results.py --v9-draft2 --v9-draft2-rev 3 --out $S/results_rev3
run gen_rev3 $P -u manuscript_review/gen_supplement.py --v9-draft2-at 43f4a56 --v9-draft2-rev 3 --out-dir $S/draft2_rev3 --results-part $S/results_rev3
mkdir -p $S/verify_rev3
run verify_rev3 $P -u manuscript_review/verify_supplement.py --v9-draft2 --v9-draft2-rev 3 --out-dir $S/verify_rev3
# revision 4 (committed e6512a5c) reproduced: results part + draft in scratch
run supp6_rev4 $P -u manuscript_review/supp6_results.py --v9-draft2 --v9-draft2-rev 4 --out $S/results_rev4
run gen_rev4 $P -u manuscript_review/gen_supplement.py --v9-draft2-at 43f4a56 --v9-draft2-rev 4 --out-dir $S/draft2_rev4 --results-part $S/results_rev4
echo done
