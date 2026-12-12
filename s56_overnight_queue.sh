#!/bin/bash
# S56 OVERNIGHT QUEUE (TASKS.md "Machine queue (Planner)", step 6f). Six steps, in order, attached (never detached),
# each launch with its stdout / stderr captured in its own root, NLP_SOLVER_PATH set, the whole queue under
# `caffeinate -i`:
#   1  phase1x_ev_confirm_v1   launch (spec c01db7c8; the driver p515_s56_search_driver.py)   success: exit 0
#   2  ladder_3x_v1            launch (the fixed-plan module p515_s56_fixed_plan.py)          success: exit 0
#   3  ladder_1p5x_v1          launch (the fixed-plan module)                                  success: exit 0
#   4  phase2x_notv_v1         launch (the fixed-plan module)                                  success: exit 0
#   5  calibration A           p515_s56_step4_calib.py --run, spec frozen_step4_calib_spec_v5_3f7246f9.json   exit 0
#   6  calibration B           the same, instance B (the launcher refuses B unless A's record is ok)          exit 0
#   (6g, 2026-11-29: spec v4 cd6e4c52 -> v5 3f7246f9; record / log names v5_calib_<inst>_*, CALIB_TAG. The launcher's
#   --check passes B before A has run (launchable_after_A) and after A's record is ok (A recorded_ok, B launchable).)
# Before each calibration launch the queue runs the launcher's own read-only `--check --spec S` (zero solves, writes
# nothing; logs in $RESULTS/s56_overnight_queue_logs/) and stops (exit 65) when it fails: a launcher REFUSAL writes the
# write-once launcher record, which would block that instance under its spec for good.
# A step runs only if every earlier step succeeded; the queue stops at the first non-success code and prints it.
# RE-RUNNABLE after an interruption (each launcher's own resume rules; no log is ever overwritten):
#   - a phase step whose root holds results is DONE: skipped if it terminated 'confirmation_complete', else the queue
#     stops (its exit code is 5); a phase root with launch logs but no results is resumed with its NEXT invocation
#     number (the driver moves an interrupted launch aside and re-issues the block; its 4 h ceiling applies);
#   - a calibration step whose launcher record exists is DONE: skipped if the record is ok (the launcher's own success
#     condition), else the queue stops; logs without a record (a SIGKILL / SIGHUP) stop the queue: the calibration
#     roots are write-once, so the Planner decides.
# BEFORE STEP 1 (refuses, runs nothing): another copy of the queue is running (lock directory, stale only when its pid
# is dead); tracked files not clean (`git status --porcelain --untracked-files=no`); free disk below the estimated need
# of the steps not yet done (phase step: 5 x S56Q_EVAL_MIB, the largest settled eval dir measured, 549.5 MiB at 1x,
# 490.8 MiB at 2x; calibration: cap x the per-cycle eval-dir size measured on the step 4 main roots, A 140 x 521 KiB,
# B 320 x 933 KiB).
#
# Usage (author, Terminal, Claude app closed):
#   cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && bash s56_overnight_queue.sh
# Read-only form (zero solves, nothing written but the transient queue lock): `bash s56_overnight_queue.sh --check`
#   runs the refusals before step 1 and prints, per step, what the queue would do (run / resume / skip / stop),
#   including the calibration launcher's own --check as it stands now.
# Exit: 0 every step done; otherwise the failing step's code (2 refused / 3 calibration logs without a record / the
# launcher's code); 64 refused before step 1; 65 a calibration pre-check (`--check`) failed: launcher not run.
#
# Environment (defaults = the real queue; the zero-solve test sets them to stub roots):
#   S56Q_REPO, S56Q_PY, S56Q_RESULTS (parent of the four phase roots), S56Q_PHASE_EXTRA (test: --lock-path),
#   S56Q_CALIB_DIR, S56Q_CALIB_SPEC, S56Q_CALIB_TAG, S56Q_CALIB_SCRIPT, S56Q_GIT_CHECK_DIR, S56Q_EVAL_MIB, S56Q_CALIB_A_MIB,
#   S56Q_CALIB_B_MIB, S56Q_LOCK_DIR, S56Q_NO_CAFFEINATE (test only: run without caffeinate)
set -u
CHECK_ONLY=0
if [ "${1:-}" = "--check" ]; then CHECK_ONLY=1; elif [ -n "${1:-}" ]; then echo "usage: $0 [--check]"; exit 64; fi

REPO="${S56Q_REPO:-/Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation}"
PY="${S56Q_PY:-/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python}"
RESULTS="${S56Q_RESULTS:-data/SRP1/Results/P515S56}"
PHASE_EXTRA="${S56Q_PHASE_EXTRA:-}"
CALIB_DIR="${S56Q_CALIB_DIR:-data/SRP1/Results/P515S56/step4_calib_v2}"
CALIB_SPEC="${S56Q_CALIB_SPEC:-$CALIB_DIR/frozen_step4_calib_spec_v5_3f7246f9.json}"
CALIB_TAG="${S56Q_CALIB_TAG:-v5}"   # the spec's root tag: launcher records / logs ${CALIB_TAG}_calib_<inst>_*
CALIB_SCRIPT="${S56Q_CALIB_SCRIPT:-p515_s56_step4_calib.py}"
GIT_CHECK_DIR="${S56Q_GIT_CHECK_DIR:-$REPO}"
EVAL_MIB="${S56Q_EVAL_MIB:-550}"
CALIB_A_MIB="${S56Q_CALIB_A_MIB:-72}"
CALIB_B_MIB="${S56Q_CALIB_B_MIB:-292}"
LOCK_DIR="${S56Q_LOCK_DIR:-$REPO/.s56_overnight_queue.lock.d}"
QLOG="$RESULTS/s56_overnight_queue_logs"
DRIVER=p515_s56_search_driver.py
FIXED=p515_s56_fixed_plan.py
export NLP_SOLVER_PATH=/usr/local/bin/ipopt

if [ "$CHECK_ONLY" = 0 ] && [ -z "${S56Q_CAFFEINATED:-}" ] && [ -z "${S56Q_NO_CAFFEINATE:-}" ]; then
    export S56Q_CAFFEINATED=1
    exec caffeinate -i /bin/bash "$0" "$@"
fi

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
say() { echo "$(ts) $*"; }

cd "$REPO" || { say "REFUSED: cannot cd to $REPO"; exit 64; }

# ---- the queue lock (one queue per checkout) ------------------------------------------------------------------------
if mkdir "$LOCK_DIR" 2>/dev/null; then
    echo $$ > "$LOCK_DIR/pid"
else
    old=$(cat "$LOCK_DIR/pid" 2>/dev/null)
    if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
        say "REFUSED: another queue is running (pid $old, lock $LOCK_DIR); nothing run"
        exit 64
    fi
    say "stale queue lock (pid ${old:-none} dead): taken over"
    echo $$ > "$LOCK_DIR/pid"
fi
trap 'rm -f "$LOCK_DIR/pid"; rmdir "$LOCK_DIR" 2>/dev/null' EXIT

# ---- step status -----------------------------------------------------------------------------------------------------
phase_reason() {   # the terminated phase's reason ('' if no results)
    local root="$1"
    [ -f "$root/phase_results_manifest_sha256.json" ] || { echo ""; return; }
    "$PY" -c 'import json,sys; print(((json.load(open(sys.argv[1])).get("report") or {}).get("termination") or {}).get("reason"))' "$root/phase_results.json"
}
calib_record_ok() {   # 1 iff the launcher record meets the launcher's own success condition
    "$PY" -c '
import json, sys
r = json.load(open(sys.argv[1]))
rs = r.get("result_summary") or {}
ok = (r.get("error") is None and rs.get("all_exit_0") is True and rs.get("reached_cap") is True
      and (r.get("prefix_gate_post_run") or {}).get("held") is True and (r.get("monitor") or {}).get("stop_fired") is None
      and not (r.get("guard") or {}).get("verify_failures") and not (r.get("sigterm") or {}).get("n_received"))
print(1 if ok else 0)' "$1"
}
phase_done() { [ "$(phase_reason "$RESULTS/$1")" = "confirmation_complete" ]; }
calib_done() { [ -f "$CALIB_DIR/${CALIB_TAG}_calib_${1}_launcher.json" ] && [ "$(calib_record_ok "$CALIB_DIR/${CALIB_TAG}_calib_${1}_launcher.json")" = 1 ]; }

# ---- refusals before step 1 ------------------------------------------------------------------------------------------
dirty=$(git -C "$GIT_CHECK_DIR" status --porcelain --untracked-files=no 2>&1)
if [ $? -ne 0 ] || [ -n "$dirty" ]; then
    say "REFUSED: the checkout ($GIT_CHECK_DIR) is not clean for tracked files; nothing run:"
    echo "$dirty"
    exit 64
fi
need_mib=0
for r in phase1x_ev_confirm_v1 ladder_3x_v1 ladder_1p5x_v1 phase2x_notv_v1; do
    phase_done "$r" || need_mib=$((need_mib + 5 * EVAL_MIB))
done
calib_done A || need_mib=$((need_mib + CALIB_A_MIB))
calib_done B || need_mib=$((need_mib + CALIB_B_MIB))
free_kib=$(df -k "$REPO" | awk 'NR==2 {print $4}')
free_mib=$((free_kib / 1024))
say "disk: free $free_mib MiB; estimated need of the steps not done $need_mib MiB (phase step 5 x $EVAL_MIB MiB, calibration A $CALIB_A_MIB MiB, B $CALIB_B_MIB MiB)"
if [ "$free_mib" -lt "$need_mib" ]; then
    say "REFUSED: free disk $free_mib MiB < estimated need $need_mib MiB; nothing run"
    exit 64
fi

# ---- the read-only form ----------------------------------------------------------------------------------------------
if [ "$CHECK_ONLY" = 1 ]; then
    k=0
    for spec in "phase1x_ev_confirm_v1 $DRIVER" "ladder_3x_v1 $FIXED" "ladder_1p5x_v1 $FIXED" "phase2x_notv_v1 $FIXED"; do
        k=$((k+1)); name=${spec% *}; script=${spec#* }; root="$RESULTS/$name"
        if [ ! -d "$root" ]; then say "check step $k $name: no root (the queue would stop: exit 2)"; continue; fi
        reason=$(phase_reason "$root")
        i=1; while [ -e "$root/launch_$(printf %03d $i)_stdout.log" ]; do i=$((i+1)); done
        if [ "$reason" = "confirmation_complete" ]; then say "check step $k $name: done (skip)"
        elif [ -n "$reason" ]; then say "check step $k $name: terminated '$reason' (the queue would stop: exit 5)"
        elif [ "$i" -gt 1 ]; then say "check step $k $name: logs without results (would resume: $script invocation $(printf %03d $i))"
        else say "check step $k $name: would run $script launch 001 (spec $(ls "$root" | grep '^phase_spec_' | tr '\n' ' '))"; fi
    done
    for inst in A B; do
        k=$((k+1)); rec="$CALIB_DIR/${CALIB_TAG}_calib_${inst}_launcher.json"
        if [ -f "$rec" ]; then say "check step $k calibration $inst: record exists (ok: $(calib_record_ok "$rec"))"
        elif [ -e "$CALIB_DIR/${CALIB_TAG}_calib_${inst}_launch_stdout.log" ]; then say "check step $k calibration $inst: logs without a record (the queue would stop: exit 3)"
        else
            out=$("$PY" -u "$CALIB_SCRIPT" --check --spec "$CALIB_SPEC" 2>&1); prc=$?
            say "check step $k calibration $inst: would run $CALIB_SCRIPT --run --spec $CALIB_SPEC --instance $inst after its pre-check (the launcher's --check, now: exit $prc$([ $prc -ne 0 ] && echo ' -- the queue would stop here, exit 65'))"
            [ $prc -ne 0 ] && echo "$out" | tail -c 1500
        fi
    done
    [ -f "$CALIB_SPEC" ] || say "check: calibration spec $CALIB_SPEC NOT FOUND"
    say "check complete: nothing run"
    exit 0
fi

# ---- the steps -------------------------------------------------------------------------------------------------------
phase_step() {   # k name script
    local k="$1" name="$2" script="$3" root="$RESULTS/$2" reason i n rc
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
    i=1
    while [ -e "$root/launch_$(printf %03d $i)_stdout.log" ]; do i=$((i+1)); done
    n=$(printf %03d $i)
    if [ "$i" -gt 1 ]; then
        say "step $k $name: launch logs exist up to $(printf %03d $((i-1))) without results: resuming with invocation $n (the launcher's resume rule)"
    fi
    say "step $k $name: launch $n start"
    "$PY" -u "$script" --phase-run --root "$root" --take-over-stale-lock $PHASE_EXTRA > "$root/launch_${n}_stdout.log" 2> "$root/launch_${n}_stderr.log"
    rc=$?
    say "step $k $name: launch $n exit $rc"
    return $rc
}
calib_step() {   # k instance
    local k="$1" inst="$2" rec="$CALIB_DIR/${CALIB_TAG}_calib_${2}_launcher.json" out="$CALIB_DIR/${CALIB_TAG}_calib_${2}_launch_stdout.log" rc
    if [ -f "$rec" ]; then
        if [ "$(calib_record_ok "$rec")" = 1 ]; then
            say "step $k calibration $inst: launcher record exists and is ok: skipped"
            return 0
        fi
        say "step $k calibration $inst: launcher record exists and is NOT ok ($rec): queue stops"
        return 2
    fi
    if [ -e "$out" ]; then
        say "step $k calibration $inst: logs exist without a launcher record (killed without its record): not re-run (write-once roots); queue stops"
        return 3
    fi
    mkdir -p "$QLOG"
    pre="$QLOG/calib_${inst}_precheck_$(date -u +%Y%m%dT%H%M%SZ)_$$"
    "$PY" -u "$CALIB_SCRIPT" --check --spec "$CALIB_SPEC" > "${pre}_stdout.log" 2> "${pre}_stderr.log"
    rc=$?
    if [ $rc -ne 0 ]; then
        say "step $k calibration $inst: pre-check (--check, zero solves) exit $rc: launcher NOT run, nothing written in the calibration dir; refusals in ${pre}_stdout.log; queue stops"
        return 65
    fi
    say "step $k calibration $inst: pre-check ok; start"
    "$PY" -u "$CALIB_SCRIPT" --run --spec "$CALIB_SPEC" --instance "$inst" > "$out" 2> "$CALIB_DIR/${CALIB_TAG}_calib_${inst}_launch_stderr.log"
    rc=$?
    say "step $k calibration $inst: exit $rc"
    return $rc
}

say "queue start (pid $$; repo $REPO; head $(git -C "$REPO" rev-parse --short HEAD))"
phase_step 1 phase1x_ev_confirm_v1 "$DRIVER" || { rc=$?; say "queue stopped at step 1 (exit $rc)"; exit $rc; }
phase_step 2 ladder_3x_v1 "$FIXED" || { rc=$?; say "queue stopped at step 2 (exit $rc)"; exit $rc; }
phase_step 3 ladder_1p5x_v1 "$FIXED" || { rc=$?; say "queue stopped at step 3 (exit $rc)"; exit $rc; }
phase_step 4 phase2x_notv_v1 "$FIXED" || { rc=$?; say "queue stopped at step 4 (exit $rc)"; exit $rc; }
calib_step 5 A || { rc=$?; say "queue stopped at step 5 (exit $rc)"; exit $rc; }
calib_step 6 B || { rc=$?; say "queue stopped at step 6 (exit $rc)"; exit $rc; }
say "queue complete: 6/6 steps done"
exit 0
