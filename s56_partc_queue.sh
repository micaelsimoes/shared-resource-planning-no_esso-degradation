#!/bin/bash
# S56 PART C LAUNCH (TASKS.md "Author decisions on 27b86687 (2026-12-12)", Part C, step C3: the author's launch). ONE
# step, attached (never detached), its stdout / stderr captured in its own root, NLP_SOLVER_PATH set, the whole queue
# under `caffeinate -i`; modelled on s56_t5fill_queue.sh:
#   1  degr_ladder_n5_2x_v1   n5_y2030_p1_e4 x {no_ageing TV in, cycling_only TV in, cycling_only TV out}, 3 settled
#                             evaluations at concurrency 3   p515_s56_degr_ladder_n5.py --run   success: exit 0
# No evaluation step: the zero-solve evaluation is C4 (p515_s56_degr_ladder_n5_eval.py --root <root>).
# REFUSALS BEFORE THE STEP (exit 64, nothing run): another copy of this queue is running (lock directory, stale only when
# its pid is dead); another campaign is running -- the overnight queue's lock or the T5 queue's lock with a live pid, the
# harness campaign lock file (in the repository root) with a live pid, or a live process whose command line matches
# SPC_CAMPAIGN_PATTERN (any p51x_*.py harness / driver / test, s56_overnight_queue.sh, s56_t5fill_queue.sh,
# w187_terminal_chain.sh); tracked files not clean (`git status --porcelain --untracked-files=no`). Free disk >=
# SPC_EVAL_GIB (3) GiB x 3 evaluations + SPC_MARGIN_GIB (2) GiB, else the queue stops (exit 66) without launching. The
# wrapper then runs its own launch checks (code drift, committed clean, the predictions file sha256 5576d107..., the
# frozen ceiling and disk) and the driver's real-launch preflight (memory at concurrency 3, the campaign lock).
# RE-RUNNABLE after an interruption (the launcher's own resume rules; no log is ever overwritten): a root whose launch 1 is
# complete (launches/launch_001.json and its manifest) is DONE -- skipped; a root with launch logs but no complete launch
# is resumed with its NEXT invocation number (the driver moves the interrupted launch aside).
# Queue log: every queue line goes to the terminal and to $RESULTS/s56_overnight_queue_logs/partc_queue_<UTC>_<pid>.log.
#
# Usage (author, Terminal, Claude app closed):
#   cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && bash s56_partc_queue.sh
# Read-only form (zero solves; nothing written but the transient queue lock): `bash s56_partc_queue.sh --check`.
# Exit: 0 the step done; otherwise the wrapper's code (2 refused, 6 ceiling / disk, 1 crash); 64 refused (before the
# step); 66 free disk short before the step.
#
# Environment (defaults = the real queue; the zero-solve test sets them to stub roots):
#   SPC_REPO, SPC_PY, SPC_RESULTS (parent of the root), SPC_ROOT_NAME, SPC_RUN_EXTRA (test: --lock-path),
#   SPC_GIT_CHECK_DIR, SPC_EVAL_GIB, SPC_MARGIN_GIB, SPC_LOCK_DIR, SPC_OVERNIGHT_LOCK_DIR, SPC_T5_LOCK_DIR,
#   SPC_CAMPAIGN_LOCK, SPC_CAMPAIGN_PATTERN, SPC_NO_CAFFEINATE (test only: run without caffeinate)
set -u
CHECK_ONLY=0
if [ "${1:-}" = "--check" ]; then CHECK_ONLY=1; elif [ -n "${1:-}" ]; then echo "usage: $0 [--check]"; exit 64; fi

REPO="${SPC_REPO:-/Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation}"
PY="${SPC_PY:-/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python}"
RESULTS="${SPC_RESULTS:-data/SRP1/Results/P515S56}"
ROOT_NAME="${SPC_ROOT_NAME:-degr_ladder_n5_2x_v1}"
RUN_EXTRA="${SPC_RUN_EXTRA:-}"
GIT_CHECK_DIR="${SPC_GIT_CHECK_DIR:-$REPO}"
EVAL_GIB="${SPC_EVAL_GIB:-3}"
MARGIN_GIB="${SPC_MARGIN_GIB:-2}"
N_EVAL=3
LOCK_DIR="${SPC_LOCK_DIR:-$REPO/.s56_partc_queue.lock.d}"
OVERNIGHT_LOCK_DIR="${SPC_OVERNIGHT_LOCK_DIR:-$REPO/.s56_overnight_queue.lock.d}"
T5_LOCK_DIR="${SPC_T5_LOCK_DIR:-$REPO/.s56_t5fill_queue.lock.d}"
CAMPAIGN_LOCK="${SPC_CAMPAIGN_LOCK:-$REPO/.p515_s$((40 + 4))_campaign.lock}"   # the harness lock (name built: this file
#   carries no harness process-scan hazard string, as s56_t5fill_queue.sh)
CAMPAIGN_PATTERN="${SPC_CAMPAIGN_PATTERN:-p51[0-9]_[A-Za-z0-9_]*\.py|s56_overnight_queue\.sh|s56_t5fill_queue\.sh|w187_terminal_chain\.sh}"
QLOG="$RESULTS/s56_overnight_queue_logs"
WRAPPER=p515_s56_degr_ladder_n5.py
export NLP_SOLVER_PATH=/usr/local/bin/ipopt

if [ "$CHECK_ONLY" = 0 ] && [ -z "${SPC_CAFFEINATED:-}" ] && [ -z "${SPC_NO_CAFFEINATE:-}" ]; then
    export SPC_CAFFEINATED=1
    exec caffeinate -i /bin/bash "$0" "$@"
fi

cd "$REPO" || { echo "REFUSED: cannot cd to $REPO"; exit 64; }
QFILE=""
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
say() {
    local line
    line="$(ts) $*"
    echo "$line"
    if [ -n "$QFILE" ]; then echo "$line" >> "$QFILE"; fi
}

# ---- the queue lock (one Part C queue per checkout) -----------------------------------------------------------------
if mkdir "$LOCK_DIR" 2>/dev/null; then
    echo $$ > "$LOCK_DIR/pid"
else
    old=$(cat "$LOCK_DIR/pid" 2>/dev/null)
    if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
        say "REFUSED: another Part C queue is running (pid $old, lock $LOCK_DIR); nothing run"
        exit 64
    fi
    say "stale queue lock (pid ${old:-none} dead): taken over"
    echo $$ > "$LOCK_DIR/pid"
fi
trap 'rm -f "$LOCK_DIR/pid"; rmdir "$LOCK_DIR" 2>/dev/null' EXIT

# ---- another campaign running ----------------------------------------------------------------------------------------
other_campaign() {   # prints the reason and returns 0 iff another campaign is running
    local p pids d
    for d in "$OVERNIGHT_LOCK_DIR" "$T5_LOCK_DIR"; do
        p=$(cat "$d/pid" 2>/dev/null)
        if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then echo "a queue is running (pid $p, $d)"; return 0; fi
    done
    if [ -f "$CAMPAIGN_LOCK" ]; then
        p=$(SPC_LOCKFILE="$CAMPAIGN_LOCK" "$PY" -c 'import json,os; print(json.load(open(os.environ["SPC_LOCKFILE"])).get("pid") or "")' 2>/dev/null)
        if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then echo "the harness campaign lock is held by live pid $p ($CAMPAIGN_LOCK)"; return 0; fi
    fi
    pids=$(pgrep -f -- "$CAMPAIGN_PATTERN" 2>/dev/null | grep -v -x -e "$$" | tr '\n' ' ')
    if [ -n "${pids// /}" ]; then
        echo "live process(es) matching the campaign pattern: $(ps -o pid=,command= -p ${pids// /,} 2>/dev/null | cut -c1-160 | tr '\n' ';')"
        return 0
    fi
    return 1
}

root="$RESULTS/$ROOT_NAME"
done_launch() { [ -f "$root/launches/launch_001.json" ] && [ -f "$root/launches/launch_001_manifest_sha256.json" ]; }
free_gib() { df -k "$REPO" | awk 'NR==2 {printf "%d", $4 / 1048576}'; }
need=$((EVAL_GIB * N_EVAL + MARGIN_GIB))

# ---- refusals before the step ----------------------------------------------------------------------------------------
why=$(other_campaign) && { say "REFUSED: another campaign is running: $why; nothing run"; exit 64; }
dirty=$(git -C "$GIT_CHECK_DIR" status --porcelain --untracked-files=no 2>&1)
if [ $? -ne 0 ] || [ -n "$dirty" ]; then
    say "REFUSED: the checkout ($GIT_CHECK_DIR) is not clean for tracked files; nothing run:"
    echo "$dirty"
    exit 64
fi

# ---- the read-only form ----------------------------------------------------------------------------------------------
if [ "$CHECK_ONLY" = 1 ]; then
    i=1; while [ -e "$root/launch_$(printf %03d $i)_stdout.log" ]; do i=$((i+1)); done
    if [ ! -d "$root" ]; then say "check $ROOT_NAME: no root (the queue would stop: exit 2)"
    elif done_launch; then say "check $ROOT_NAME: done (skip)"
    elif [ "$i" -gt 1 ]; then say "check $ROOT_NAME: logs without a complete launch (would resume: $WRAPPER invocation $(printf %03d $i)); disk need $need GiB, free $(free_gib) GiB"
    else say "check $ROOT_NAME: would run $WRAPPER launch 001 (spec $(ls "$root" | grep '^pilot_spec_' | tr '\n' ' ')); $N_EVAL evaluation(s) at concurrency $N_EVAL; disk need $need GiB, free $(free_gib) GiB"; fi
    say "check complete: nothing run"
    exit 0
fi

mkdir -p "$QLOG"
QFILE="$QLOG/partc_queue_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"

say "queue start (pid $$; repo $REPO; head $(git -C "$REPO" rev-parse --short HEAD); queue log $QFILE)"
if [ ! -d "$root" ]; then
    say "step 1 $ROOT_NAME: REFUSED: no root $root"
    exit 2
fi
if done_launch; then
    say "step 1 $ROOT_NAME: launch 001 complete: skipped"
    say "queue complete: 1/1 step done"
    exit 0
fi
if why=$(other_campaign); then
    say "step 1 $ROOT_NAME: REFUSED: another campaign is running: $why; not launched"
    exit 64
fi
free=$(free_gib)
say "step 1 $ROOT_NAME: disk free $free GiB, need $need GiB ($N_EVAL evaluation(s) x $EVAL_GIB GiB + $MARGIN_GIB GiB)"
if [ "$free" -lt "$need" ]; then
    say "step 1 $ROOT_NAME: free disk $free GiB < need $need GiB: not launched; queue stops"
    exit 66
fi
i=1
while [ -e "$root/launch_$(printf %03d $i)_stdout.log" ]; do i=$((i+1)); done
n=$(printf %03d $i)
if [ "$i" -gt 1 ]; then
    say "step 1 $ROOT_NAME: launch logs exist up to $(printf %03d $((i-1))) without a complete launch: resuming with invocation $n (the launcher's resume rule)"
fi
say "step 1 $ROOT_NAME: launch $n start"
"$PY" -u "$WRAPPER" --run --root "$root" --take-over-stale-lock $RUN_EXTRA > "$root/launch_${n}_stdout.log" 2> "$root/launch_${n}_stderr.log"
rc=$?
say "step 1 $ROOT_NAME: launch $n exit $rc (stdout $root/launch_${n}_stdout.log, stderr $root/launch_${n}_stderr.log)"
if [ "$rc" -ne 0 ]; then
    say "queue stopped at step 1 (exit $rc)"
    exit $rc
fi
if [ -f "$root/launches/launch_001.json" ]; then
    say "step 1 $ROOT_NAME: child exit codes: $("$PY" -c 'import json,sys; print(" ".join(r["label"] + "=" + str(r["exit_code"]) for r in json.load(open(sys.argv[1]))["records"]))' "$root/launches/launch_001.json")"
fi
say "queue complete: 1/1 step done"
exit 0
