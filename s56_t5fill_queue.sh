#!/bin/bash
# S56 T5 COMPLETION QUEUE (TASKS.md "Table 5 completion runs (author order, 2026-12-09)", step T5-b). Two steps, in order,
# attached (never detached), each launch with its stdout / stderr captured in its own root, NLP_SOLVER_PATH set, the
# whole queue under `caffeinate -i`; modelled on s56_overnight_queue.sh:
#   1  t5fill_1x_v1   Launch A, old level 1.0 (new 0.5x), 3 settled evaluations   p515_s56_fixed_plan.py   success: exit 0
#   2  t5fill_2x_v1   Launch B, old level 2.0 (new 1x),   1 settled evaluation    p515_s56_fixed_plan.py   success: exit 0
# Step 2 runs only if step 1 succeeded; the queue stops at the first non-success code and prints it. No evaluation step:
# the zero-solve evaluation is T5-c (as in run 1, the evaluation was not part of the overnight queue).
# REFUSALS BEFORE STEP 1 (exit 64, nothing run): another copy of this queue is running (lock directory, stale only when its
# pid is dead); another campaign is running -- the overnight queue's lock with a live pid, the harness campaign lock
# file (in the repository root) with a live pid, or a live process whose command line matches S5T_CAMPAIGN_PATTERN (any
# p51x_*.py harness / driver / test, s56_overnight_queue.sh, w187_terminal_chain.sh); tracked files not clean
# (`git status --porcelain --untracked-files=no`). BEFORE EACH STEP: the campaign checks again (exit 64) and free disk
# >= S5T_EVAL_GIB (3) GiB x the step's evaluations + S5T_MARGIN_GIB (2) GiB, else the queue stops (exit 66) without
# launching the step.
# RE-RUNNABLE after an interruption (the launcher's own resume rules; no log is ever overwritten): a step whose root holds
# results is DONE -- skipped if it terminated 'confirmation_complete', else the queue stops (exit 5); a root with launch
# logs but no results is resumed with its NEXT invocation number (the driver moves the interrupted launch aside).
# Queue log: every queue line goes to the terminal and to $RESULTS/s56_overnight_queue_logs/t5fill_queue_<UTC>_<pid>.log.
#
# Usage (author, Terminal, Claude app closed):
#   cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && bash s56_t5fill_queue.sh
# Read-only form (zero solves; nothing written but the transient queue lock): `bash s56_t5fill_queue.sh --check`.
# Exit: 0 both steps done; otherwise the failing step's code (2 refused, 5 not all settled, 6 ceiling, 1 crash); 64
# refused (before step 1, or another campaign found before a step); 66 free disk short before a step.
#
# Environment (defaults = the real queue; the zero-solve test sets them to stub roots):
#   S5T_REPO, S5T_PY, S5T_RESULTS (parent of the two roots), S5T_PHASE_EXTRA (test: --lock-path), S5T_GIT_CHECK_DIR,
#   S5T_EVAL_GIB, S5T_MARGIN_GIB, S5T_LOCK_DIR, S5T_OVERNIGHT_LOCK_DIR, S5T_CAMPAIGN_LOCK, S5T_CAMPAIGN_PATTERN,
#   S5T_NO_CAFFEINATE (test only: run without caffeinate)
set -u
CHECK_ONLY=0
if [ "${1:-}" = "--check" ]; then CHECK_ONLY=1; elif [ -n "${1:-}" ]; then echo "usage: $0 [--check]"; exit 64; fi

REPO="${S5T_REPO:-/Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation}"
PY="${S5T_PY:-/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python}"
RESULTS="${S5T_RESULTS:-data/SRP1/Results/P515S56}"
PHASE_EXTRA="${S5T_PHASE_EXTRA:-}"
GIT_CHECK_DIR="${S5T_GIT_CHECK_DIR:-$REPO}"
EVAL_GIB="${S5T_EVAL_GIB:-3}"
MARGIN_GIB="${S5T_MARGIN_GIB:-2}"
LOCK_DIR="${S5T_LOCK_DIR:-$REPO/.s56_t5fill_queue.lock.d}"
OVERNIGHT_LOCK_DIR="${S5T_OVERNIGHT_LOCK_DIR:-$REPO/.s56_overnight_queue.lock.d}"
CAMPAIGN_LOCK="${S5T_CAMPAIGN_LOCK:-$REPO/.p515_s$((40 + 4))_campaign.lock}"   # the harness lock (name built: this file
#   carries no harness process-scan hazard string, as s56_overnight_queue.sh)
CAMPAIGN_PATTERN="${S5T_CAMPAIGN_PATTERN:-p51[0-9]_[A-Za-z0-9_]*\.py|s56_overnight_queue\.sh|w187_terminal_chain\.sh}"
QLOG="$RESULTS/s56_overnight_queue_logs"
FIXED=p515_s56_fixed_plan.py
STEPS="t5fill_1x_v1:3 t5fill_2x_v1:1"   # root:evaluations
export NLP_SOLVER_PATH=/usr/local/bin/ipopt

if [ "$CHECK_ONLY" = 0 ] && [ -z "${S5T_CAFFEINATED:-}" ] && [ -z "${S5T_NO_CAFFEINATE:-}" ]; then
    export S5T_CAFFEINATED=1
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

# ---- the queue lock (one T5 queue per checkout) ---------------------------------------------------------------------
if mkdir "$LOCK_DIR" 2>/dev/null; then
    echo $$ > "$LOCK_DIR/pid"
else
    old=$(cat "$LOCK_DIR/pid" 2>/dev/null)
    if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
        say "REFUSED: another T5 queue is running (pid $old, lock $LOCK_DIR); nothing run"
        exit 64
    fi
    say "stale queue lock (pid ${old:-none} dead): taken over"
    echo $$ > "$LOCK_DIR/pid"
fi
trap 'rm -f "$LOCK_DIR/pid"; rmdir "$LOCK_DIR" 2>/dev/null' EXIT

# ---- another campaign running ----------------------------------------------------------------------------------------
other_campaign() {   # prints the reason and returns 0 iff another campaign is running
    local p pids
    p=$(cat "$OVERNIGHT_LOCK_DIR/pid" 2>/dev/null)
    if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then echo "the overnight queue is running (pid $p, $OVERNIGHT_LOCK_DIR)"; return 0; fi
    if [ -f "$CAMPAIGN_LOCK" ]; then
        p=$(S5T_LOCKFILE="$CAMPAIGN_LOCK" "$PY" -c 'import json,os; print(json.load(open(os.environ["S5T_LOCKFILE"])).get("pid") or "")' 2>/dev/null)
        if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then echo "the harness campaign lock is held by live pid $p ($CAMPAIGN_LOCK)"; return 0; fi
    fi
    pids=$(pgrep -f -- "$CAMPAIGN_PATTERN" 2>/dev/null | grep -v -x -e "$$" | tr '\n' ' ')
    if [ -n "${pids// /}" ]; then
        echo "live process(es) matching the campaign pattern: $(ps -o pid=,command= -p ${pids// /,} 2>/dev/null | cut -c1-160 | tr '\n' ';')"
        return 0
    fi
    return 1
}

# ---- step status -----------------------------------------------------------------------------------------------------
phase_reason() {   # the terminated phase's reason ('' if no results)
    local root="$1"
    [ -f "$root/phase_results_manifest_sha256.json" ] || { echo ""; return; }
    "$PY" -c 'import json,sys; print(((json.load(open(sys.argv[1])).get("report") or {}).get("termination") or {}).get("reason"))' "$root/phase_results.json"
}
free_gib() { df -k "$REPO" | awk 'NR==2 {printf "%d", $4 / 1048576}'; }

# ---- refusals before step 1 ------------------------------------------------------------------------------------------
why=$(other_campaign) && { say "REFUSED: another campaign is running: $why; nothing run"; exit 64; }
dirty=$(git -C "$GIT_CHECK_DIR" status --porcelain --untracked-files=no 2>&1)
if [ $? -ne 0 ] || [ -n "$dirty" ]; then
    say "REFUSED: the checkout ($GIT_CHECK_DIR) is not clean for tracked files; nothing run:"
    echo "$dirty"
    exit 64
fi

# ---- the read-only form ----------------------------------------------------------------------------------------------
if [ "$CHECK_ONLY" = 1 ]; then
    k=0
    for s in $STEPS; do
        k=$((k+1)); name=${s%:*}; n_eval=${s#*:}; root="$RESULTS/$name"; need=$((EVAL_GIB * n_eval + MARGIN_GIB))
        if [ ! -d "$root" ]; then say "check step $k $name: no root (the queue would stop: exit 2)"; continue; fi
        reason=$(phase_reason "$root")
        i=1; while [ -e "$root/launch_$(printf %03d $i)_stdout.log" ]; do i=$((i+1)); done
        if [ "$reason" = "confirmation_complete" ]; then say "check step $k $name: done (skip)"
        elif [ -n "$reason" ]; then say "check step $k $name: terminated '$reason' (the queue would stop: exit 5)"
        elif [ "$i" -gt 1 ]; then say "check step $k $name: logs without results (would resume: $FIXED invocation $(printf %03d $i)); disk need $need GiB, free $(free_gib) GiB"
        else say "check step $k $name: would run $FIXED launch 001 (spec $(ls "$root" | grep '^phase_spec_' | tr '\n' ' ')); $n_eval evaluation(s); disk need $need GiB, free $(free_gib) GiB"; fi
    done
    say "check complete: nothing run"
    exit 0
fi

mkdir -p "$QLOG"
QFILE="$QLOG/t5fill_queue_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"

# ---- the steps -------------------------------------------------------------------------------------------------------
phase_step() {   # k name n_evaluations
    local k="$1" name="$2" n_eval="$3" root="$RESULTS/$2" reason i n rc need free why
    if [ ! -d "$root" ]; then
        say "step $k $name: REFUSED: no root $root"
        return 2
    fi
    reason=$(phase_reason "$root")
    if [ "$reason" = "confirmation_complete" ]; then
        say "step $k $name: results exist (confirmation_complete): skipped"
        return 0
    elif [ -n "$reason" ]; then
        say "step $k $name: results exist with termination '$reason' (not a success): queue stops"
        return 5
    fi
    if why=$(other_campaign); then
        say "step $k $name: REFUSED: another campaign is running: $why; not launched"
        return 64
    fi
    need=$((EVAL_GIB * n_eval + MARGIN_GIB)); free=$(free_gib)
    say "step $k $name: disk free $free GiB, need $need GiB ($n_eval evaluation(s) x $EVAL_GIB GiB + $MARGIN_GIB GiB)"
    if [ "$free" -lt "$need" ]; then
        say "step $k $name: free disk $free GiB < need $need GiB: not launched; queue stops"
        return 66
    fi
    i=1
    while [ -e "$root/launch_$(printf %03d $i)_stdout.log" ]; do i=$((i+1)); done
    n=$(printf %03d $i)
    if [ "$i" -gt 1 ]; then
        say "step $k $name: launch logs exist up to $(printf %03d $((i-1))) without results: resuming with invocation $n (the launcher's resume rule)"
    fi
    say "step $k $name: launch $n start"
    "$PY" -u "$FIXED" --phase-run --root "$root" --take-over-stale-lock $PHASE_EXTRA > "$root/launch_${n}_stdout.log" 2> "$root/launch_${n}_stderr.log"
    rc=$?
    say "step $k $name: launch $n exit $rc (stdout $root/launch_${n}_stdout.log, stderr $root/launch_${n}_stderr.log)"
    return $rc
}

say "queue start (pid $$; repo $REPO; head $(git -C "$REPO" rev-parse --short HEAD); queue log $QFILE)"
k=0
for s in $STEPS; do
    k=$((k+1))
    phase_step "$k" "${s%:*}" "${s#*:}" || { rc=$?; say "queue stopped at step $k (exit $rc)"; exit $rc; }
done
say "queue complete: 2/2 steps done"
exit 0
