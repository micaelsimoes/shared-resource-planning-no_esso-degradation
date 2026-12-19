"""P5.15 S56 step 4 CALIBRATION RE-RUN: derive the frozen spec v5 from spec v4 cd6e4c52 (zero solves, reads only).

Why (TASKS.md order 6g, 2026-11-29): v4 cannot launch. (a) The committed 6f tests-v1 files and five untracked stub files
under fixed_plan_tests_v1/ carry the v4 identifier `frozen_step4_calib_spec_v4_`, so v4's collision scan
(tracked_artefacts, file_names) refuses A and B; (b) v4's launcher checked EVERY campaign root absent, so B was refused
once A's root existed. (b) is fixed in the launcher (p515_s56_step4_calib.py: the root check covers the instance being
launched only; B after A by `record_ok`, the queue's success condition). (a) is avoided by RENAMING: v5 = v4 loaded
verbatim, then ONLY
  * version 5, predecessor (v4 path, sha256, relation), why_v5 (new: the derivation record; the launcher reads
    why_v5.derivation_script);
  * the root tag v4 -> v5: roots.root_tag, roots.campaign_roots.calib.{A,B}, i_arms_instances_cap.runs[*].campaign_root
    (the campaign ids `s56s4calib_v5_calib_{A,B}` and the record / log names `v5_calib_{A,B}_*` follow from the tag);
  * collision_scan.identifiers: the three v4-tagged identifiers renamed to v5 (`step4_calib_v2`, the main dir, kept);
  * code pins re-pinned: every {path: *.py, sha256} in the spec re-read from disk;
are set. Nothing is deleted or moved. Every other key path must be byte-equal to v4 (`ALLOWED` below; a key-path diff
refuses anything else), and every non-code {path, sha256} pin must still hold on disk. The main dir stays
step4_calib_v2/ (v4 never launched: no v4 root, no v4 record exists; v4's spec and build evidence stay there). The
v4-worded prose (stage, failure_policy, stops.sigterm, why_v4, vi_predictions.changed_in_v4, ...) is carried verbatim.
Serialisation as v1-v4 (json.dumps indent 1, sort_keys, default=str); the file name carries the first 8 hex digits of
the text's sha256.

MODES (zero-solve; SolveProfileGuard(permitted=()) installed before any project import, verified at 0):
  --draft --out-dir D     a DRAFT v5 (`draft_step4_calib_spec_v5_<sha8>.json`, tests only) + its v4->v5 diff
  --freeze                the frozen v5 into step4_calib_v2/ (refuses if one exists) + the machine diff v4 -> v5
                          (build_v5/spec_diff_v4_to_v5_<sha8>.json, write-once)
Usage: <canonical python> p515_s56_step4_calib_spec_v5_derive.py --freeze
"""
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
os.chdir(REPO)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 calibration spec v5 derivation (zero-solve)').install()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from copy import deepcopy  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

RES = os.path.join('data', 'SRP1', 'Results', 'P515S56')
MAIN_DIR = os.path.join(RES, 'step4_calib_v2')
V4 = os.path.join(MAIN_DIR, 'frozen_step4_calib_spec_v4_cd6e4c52.json')
V4_SHA8 = 'cd6e4c52'
V5_PREFIX = 'frozen_step4_calib_spec_v5_'
DRAFT_PREFIX = 'draft_step4_calib_spec_v5_'
BUILD_DIR = os.path.join(MAIN_DIR, 'build_v5')
OLD_TAG, TAG = 'v4', 'v5'
PHASE = 'calib'
LAUNCHER = 'p515_s56_step4_calib.py'
EVALUATOR = 'p515_s56_step4_calib_evaluate.py'

# every key path allowed to differ from v4, with its category (the task: identifiers / roots / names / pins /
# predecessor); anything else refuses the build
ALLOWED = (
    (r'version', 'predecessor'),
    (r'predecessor(\..+)?', 'predecessor'),
    (r'why_v5(\..+)?', 'predecessor'),
    (r'roots\.root_tag', 'roots'),
    (r'roots\.campaign_roots\.calib\.(A|B)', 'roots'),
    (r'i_arms_instances_cap\.runs\.\d+\.campaign_root', 'roots'),
    (r'collision_scan\.identifiers\.\d+', 'identifiers'),
)


def _utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _load(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def _git(*args):
    return subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


def paths(obj, prefix=()):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            out.update(paths(v, prefix + (str(k),)))
        return out
    if isinstance(obj, list):
        out = {}
        for i, v in enumerate(obj):
            out.update(paths(v, prefix + (str(i),)))
        return out
    return {'.'.join(prefix): obj}


def root(inst):
    return os.path.join(REPO, MAIN_DIR, f'campaign_s56s4calib_{TAG}_{PHASE}_{inst}')


def pins(obj, prefix=()):
    """Every dict {path, sha256} in the spec: [(dotted key path of the dict, path)]."""
    out = []
    if isinstance(obj, dict):
        if isinstance(obj.get('path'), str) and isinstance(obj.get('sha256'), str):
            out.append(('.'.join(prefix), obj['path']))
        for k, v in obj.items():
            out.extend(pins(v, prefix + (str(k),)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(pins(v, prefix + (str(i),)))
    return out


def _at(obj, dotted):
    for part in dotted.split('.'):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def category(k):
    for pat, cat in ALLOWED:
        if re.fullmatch(pat, k):
            return cat
    return None


def diff(v4, v5, code_pins):
    p4, p5 = paths(v4), paths(v5)
    rows, bad = [], []
    for k in sorted(set(p4) | set(p5)):
        a, b = p4.get(k, '<absent>'), p5.get(k, '<absent>')
        if a == b:
            continue
        cat = category(k) or ('pins' if any(k == f'{d}.sha256' for d in code_pins) else None)
        rows.append({'path': k, 'v4': a, 'v5': b, 'category': cat})
        if cat is None:
            bad.append(k)
    return rows, bad


def build_v5():
    v4_sha = sha(V4)
    if not v4_sha.startswith(V4_SHA8):
        raise SystemExit(f'v4 sha256 {v4_sha} is not {V4_SHA8}')
    v4 = _load(V4)
    if v4.get('version') != 4 or v4['roots']['root_tag'] != OLD_TAG:
        raise SystemExit('the predecessor is not spec v4 with root tag v4')
    v5 = deepcopy(v4)
    v5['version'] = 5
    v5['predecessor'] = {
        'path': V4, 'sha256': v4_sha,
        'relation': ('spec v4 cd6e4c52 (committed 00751859; NEVER launched: no v4 campaign root and no v4 launcher record '
                     'exist; the overnight queue run 1 stopped at its read-only pre-check, exit 65). v5 is v4 with the '
                     'root tag, the campaign roots, the campaign ids, the record / log names and the collision-scan '
                     'identifiers renamed to v5, the code pins re-read, and why_v5; every other v4 key is verbatim. The '
                     'main dir step4_calib_v2/ is shared with v4 (v4\'s spec and build evidence stay there, unchanged)')}
    # roots and names (the campaign ids and record names are derived from the tag by the launcher)
    v5['roots']['root_tag'] = TAG
    v5['roots']['campaign_roots'][PHASE] = {i: root(i) for i in sorted(v4['roots']['campaign_roots'][PHASE])}
    for r in v5['i_arms_instances_cap']['runs']:
        r['campaign_root'] = root(r['instance'])
    ren = {f's56s4calib_{OLD_TAG}_{PHASE}_A': f's56s4calib_{TAG}_{PHASE}_A',
           f's56s4calib_{OLD_TAG}_{PHASE}_B': f's56s4calib_{TAG}_{PHASE}_B',
           f'frozen_step4_calib_spec_{OLD_TAG}_': V5_PREFIX}
    v5['collision_scan']['identifiers'] = [ren.get(x, x) for x in v4['collision_scan']['identifiers']]
    if any(OLD_TAG in x for x in v5['collision_scan']['identifiers']):
        raise SystemExit(f"a v4 identifier survives: {v5['collision_scan']['identifiers']}")
    # pins: code re-read, everything else must still hold
    code_pins, data_pins = [], []
    for d, p in pins(v5):
        (code_pins if p.endswith('.py') else data_pins).append((d, p))
    repinned = {}
    for d, p in code_pins:
        _at(v5, d)['sha256'] = sha(p)
        repinned[d] = {'path': p, 'v4': _at(v4, d)['sha256'], 'v5': _at(v5, d)['sha256'],
                       'changed': _at(v4, d)['sha256'] != _at(v5, d)['sha256']}
    stale = [(d, p) for d, p in data_pins if sha(p) != _at(v5, d)['sha256']]
    if stale:
        raise SystemExit(f'non-code pins no longer hold on disk (not re-pinned; stop and report): {stale}')
    # the derivation record
    v5['why_v5'] = {
        'reason': ('TASKS.md order 6g (2026-11-29): v4 cannot launch -- (a) committed 6f tests-v1 files '
                   '(fixed_plan_tests_v1/fixed_plan_tests.json, manifest_sha256.json) and five untracked stubs '
                   '(fixed_plan_tests_v1/f10/*/calib/frozen_step4_calib_spec_v4_test.json) carry the v4 identifier '
                   'frozen_step4_calib_spec_v4_, so the v4 collision scan refuses A and B (tracked_artefacts, file_names); '
                   '(b) the v4 launcher checked every campaign root absent, so B was refused once A had run. (a): '
                   'avoided by renaming to v5 (no file deleted or moved); (b): fixed in the launcher'),
        'derivation_script': os.path.basename(__file__),
        'launcher_change_6g': ('p515_s56_step4_calib.py: collision_scan(spec, inst) checks only the launched / checked '
                               'instance\'s campaign root absent; B is refused at --run unless A\'s launcher record '
                               'exists and is ok by record_ok (= calib_record_ok of s56_overnight_queue.sh: no error, '
                               'exit 0 at the cap, post-run prefix gate held, no declared stop, no guard failure, no '
                               'SIGTERM); --check reports per instance: an existing record as recorded_ok / '
                               'recorded_not_ok (refusal), otherwise the pre-launch assertions, and for B before A has '
                               'run (no A record, A root absent) launchable_after_A (not a refusal), after A ok '
                               'launchable, A record not ok or A root without a record: refused. collision_scan.searched '
                               '("the campaign roots\' existence") is read per instance: each launch checks its own root'),
        'renamed': {'root_tag': [OLD_TAG, TAG],
                    'campaign_roots': {i: [v4['roots']['campaign_roots'][PHASE][i], v5['roots']['campaign_roots'][PHASE][i]]
                                       for i in sorted(v5['roots']['campaign_roots'][PHASE])},
                    'campaign_ids': {i: [f's56s4calib_{OLD_TAG}_{PHASE}_{i}', f's56s4calib_{TAG}_{PHASE}_{i}']
                                     for i in ('A', 'B')},
                    'launcher_records': {i: [f'{OLD_TAG}_{PHASE}_{i}_launcher.json', f'{TAG}_{PHASE}_{i}_launcher.json']
                                         for i in ('A', 'B')},
                    'collision_scan_identifiers': [v4['collision_scan']['identifiers'],
                                                   v5['collision_scan']['identifiers']],
                    'spec_file_prefix': [f'frozen_step4_calib_spec_{OLD_TAG}_', V5_PREFIX]},
        'code_pins_repinned': repinned,
        'non_code_pins_checked_on_disk': [d for d, _p in data_pins],
        'allowed_change_categories': {pat: cat for pat, cat in ALLOWED} | {'<code pin>.sha256': 'pins'},
        'kept_from_v4_explicitly': ['caps A 140 / B 320', 'instances A (2025|Winter) and B ({2025, 2035} x Summer)',
                                    'prefix 46 / 107 bitwise and its excluded keys', 'C9 recorded only (option d)',
                                    'the Expert\'s frozen decision rule (verbatim)', 'required quantities',
                                    'every prediction (C1-C10, M1)', 'B projection stop 4.5 h at cycle 20',
                                    'SIGTERM handling (stops.sigterm)', 'serial A then B, one lock per checkout',
                                    'main dir step4_calib_v2/', 'the v4-worded prose, verbatim'],
        'code_sha256_at_freeze': {f: sha(f) for f in (LAUNCHER, EVALUATOR, os.path.basename(__file__))},
        'git_head_at_freeze': _git('rev-parse', 'HEAD'),
        'tasks_sha256_at_freeze': sha('TASKS.md'),
        'v4_roots_absent_at_freeze': {i: not os.path.exists(p) for i, p in v4['roots']['campaign_roots'][PHASE].items()},
        'v4_records_absent_at_freeze': {i: not os.path.exists(os.path.join(MAIN_DIR, f'{OLD_TAG}_{PHASE}_{i}_launcher.json'))
                                        for i in ('A', 'B')},
    }
    if not all(v5['why_v5']['v4_roots_absent_at_freeze'].values()) or \
            not all(v5['why_v5']['v4_records_absent_at_freeze'].values()):
        raise SystemExit('a v4 root or record exists: v4 was launched; stop and report')
    rows, bad = diff(v4, v5, [d for d, _p in code_pins])
    if bad:
        raise SystemExit(f'changes from v4 outside identifiers / roots / names / pins / predecessor (stop and report): '
                         f'{bad}')
    return v5, rows, v4_sha


def write_spec(v5, rows, v4_sha, out_dir, prefix, diff_dir):
    os.makedirs(out_dir, exist_ok=True)
    if any(f.startswith(prefix) for f in os.listdir(out_dir)):
        raise SystemExit(f'a spec with prefix {prefix} already exists in {out_dir}')
    text = json.dumps(v5, indent=1, sort_keys=True, default=str)
    digest = hashlib.sha256(text.encode()).hexdigest()
    path = os.path.join(out_dir, f'{prefix}{digest[:8]}.json')
    with open(path, 'x', encoding='utf-8') as handle:
        handle.write(text)
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r['category'], []).append(r['path'])
    d = {'schema': 'p515_s56_step4_calib_spec_diff_v1', 'utc': _utc(), 'script': os.path.basename(__file__),
         'script_sha256': sha(os.path.abspath(__file__)), 'from': {'path': V4, 'sha256': v4_sha},
         'to': {'path': path, 'sha256': digest}, 'n_changed_paths': len(rows), 'by_category': by_cat,
         'changed': rows, 'outside_allowed_categories': [],
         'guard': {'counts': dict(GUARD.counts), 'verify_failures': GUARD.verify(0)}}
    os.makedirs(diff_dir, exist_ok=True)
    dpath = os.path.join(diff_dir, f'spec_diff_v4_to_v5_{digest[:8]}.json')
    with open(dpath, 'x', encoding='utf-8') as handle:
        json.dump(d, handle, indent=1, sort_keys=True, default=str)
    print(json.dumps({'path': path, 'sha256': digest, 'diff': dpath, 'n_changed_paths_vs_v4': len(rows),
                      'by_category': by_cat, 'guard': d['guard']}, indent=1))
    return 0 if not d['guard']['verify_failures'] else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--draft', action='store_true')
    ap.add_argument('--freeze', action='store_true')
    ap.add_argument('--out-dir')
    a = ap.parse_args()
    if a.draft and a.out_dir:
        v5, rows, v4_sha = build_v5()
        return write_spec(v5, rows, v4_sha, a.out_dir, DRAFT_PREFIX, a.out_dir)
    if a.freeze:
        v5, rows, v4_sha = build_v5()
        return write_spec(v5, rows, v4_sha, MAIN_DIR, V5_PREFIX, BUILD_DIR)
    ap.error('--draft --out-dir D | --freeze')


if __name__ == '__main__':
    sys.exit(main())
