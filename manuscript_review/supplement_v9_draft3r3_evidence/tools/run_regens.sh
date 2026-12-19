#!/bin/bash
# W-v9k: sequential, attached regenerations and reproductions (zero solves) with the W-v9k writers (committed cc2ab490);
# each job's stdout and stderr captured. Canonical (default) Tectonic cache except the W-v9b revision-1 reproduction,
# which uses W-v9e's scratch copy of W-v9b's cache (\texttt needs lmmono10, absent from the canonical cache).
# W-v9k: adapted from supplement_v9_draft3r2_evidence/tools/run_regens.sh (W-v9j): new scratch root; draft 3 revision 2
# (part + draft) reproduced against the committed revision 2 and its verifier run (result into scratch); the revision-3
# determinism rebuild is run separately (determinism/). W-v9j: adapted from supplement_v9_draft3_evidence/tools/run_regens.sh (W-v9d): new scratch root; draft 3 (revision 1: part +
# draft) reproduced against the committed draft 3; the verifiers of every earlier v9 mode (draft 1, draft 2 revs 1-4,
# draft 3) and of v8 final and v8 drafts 1-4 run with results into scratch; the revision-2 determinism rebuild is run
# separately (determinism/).
set -u
unset TECTONIC_CACHE_DIR
cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation
P=/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python
S=/private/tmp/claude-501/s/455958068561/scratchpad/w_v9k/rg
L=$S/logs; mkdir -p $L
run() { name=$1; shift; echo "== $name: $*"; "$@" > $L/$name.stdout.log 2> $L/$name.stderr.log; echo "   rc=$?"; }
for N in 2 3 4 5 6 7; do run gen_v$N $P -u manuscript_review/gen_supplement.py --out-dir $S/v$N --regenerate-version $N; done
run gen_draft1 $P -u manuscript_review/gen_supplement.py --v8-draft --out-dir $S/draft1
run gen_draft2 $P -u manuscript_review/gen_supplement.py --v8-draft-at 31667b4 --out-dir $S/draft2
run gen_draft3 $P -u manuscript_review/gen_supplement.py --v8-draft-at 31667b4 --v8-rev 3 --out-dir $S/draft3
run gen_draft4 $P -u manuscript_review/gen_supplement.py --v8-draft-at 31667b4 --v8-rev 4 --out-dir $S/draft4
run gen_v8_final $P -u manuscript_review/gen_supplement.py --v8-final-at b5e6550 --out-dir $S/v8
run gen_v9_draft1 $P -u manuscript_review/gen_supplement.py --v9-draft1-at 43f4a56 --out-dir $S/v9d1
mkdir -p $S/verify_v9_draft1 $S/verify_v8_final $S/verify_v8_draft1 $S/verify_v8_draft2 $S/verify_v8_draft3 $S/verify_v8_draft4
run verify_v9_draft1 $P -u manuscript_review/verify_supplement.py --v9-draft1 --out-dir $S/verify_v9_draft1
run verify_v8_final $P -u manuscript_review/verify_supplement.py --v8-final --out-dir $S/verify_v8_final
run verify_v8_draft1 $P -u manuscript_review/verify_supplement.py --v8-draft --out-dir $S/verify_v8_draft1
run verify_v8_draft2 $P -u manuscript_review/verify_supplement.py --v8-draft2 --out-dir $S/verify_v8_draft2
run verify_v8_draft3 $P -u manuscript_review/verify_supplement.py --v8-draft3 --out-dir $S/verify_v8_draft3
run verify_v8_draft4 $P -u manuscript_review/verify_supplement.py --v8-draft4 --out-dir $S/verify_v8_draft4
# W-v9b revision 1 (proposal map and wording) reproduced: results part + draft in scratch, W-v9b's cache (scratch copy)
run supp6_rev1 $P -u manuscript_review/supp6_results.py --v9-draft2 --v9-draft2-rev 1 --locmap manuscript_review/supplement_v9_build/s12_location_map_draft2_proposal.csv --out $S/results_rev1
export TECTONIC_CACHE_DIR=/private/tmp/claude-501/s/455958068561/scratchpad/w_v9e/tectonic_cache_lmtt_copy
run gen_rev1 $P -u manuscript_review/gen_supplement.py --v9-draft2-at 43f4a56 --v9-draft2-rev 1 --out-dir $S/draft2_rev1 --results-part $S/results_rev1
unset TECTONIC_CACHE_DIR
mkdir -p $S/verify_rev1
run verify_rev1 $P -u manuscript_review/verify_supplement.py --v9-draft2 --v9-draft2-rev 1 --supplement-dir $S/draft2_rev1 --out-dir $S/verify_rev1
# draft 2 revisions 2, 3, 4 (committed) reproduced: results part + draft in scratch; each verifier on the committed draft
for R in 2 3 4; do
  run supp6_rev$R $P -u manuscript_review/supp6_results.py --v9-draft2 --v9-draft2-rev $R --out $S/results_rev$R
  run gen_rev$R $P -u manuscript_review/gen_supplement.py --v9-draft2-at 43f4a56 --v9-draft2-rev $R --out-dir $S/draft2_rev$R --results-part $S/results_rev$R
  mkdir -p $S/verify_rev$R
  run verify_rev$R $P -u manuscript_review/verify_supplement.py --v9-draft2 --v9-draft2-rev $R --out-dir $S/verify_rev$R
done
# draft 3 (revision 1; committed c0831cbc / 4c6946b7) reproduced: results part + draft in scratch; its verifier on the
# committed draft (result into scratch)
run supp6_d3 $P -u manuscript_review/supp6_results.py --v9-draft3 --out $S/results_d3
run gen_d3 $P -u manuscript_review/gen_supplement.py --v9-draft3-at 43f4a56 --out-dir $S/draft3_rev1 --results-part $S/results_d3
mkdir -p $S/verify_d3
run verify_d3 $P -u manuscript_review/verify_supplement.py --v9-draft3 --out-dir $S/verify_d3
# W-v9k: draft 3 revision 2 (committed 6f686b23 / 8bb86797) reproduced: results part + draft in scratch; its verifier on
# the committed revision 2 (result into scratch)
run supp6_d3r2 $P -u manuscript_review/supp6_results.py --v9-draft3 --v9-draft3-rev 2 --out $S/results_d3r2
run gen_d3r2 $P -u manuscript_review/gen_supplement.py --v9-draft3-at 43f4a56 --v9-draft3-rev 2 --out-dir $S/draft3_rev2 --results-part $S/results_d3r2
mkdir -p $S/verify_d3r2
run verify_d3r2 $P -u manuscript_review/verify_supplement.py --v9-draft3 --v9-draft3-rev 2 --out-dir $S/verify_d3r2
echo done
