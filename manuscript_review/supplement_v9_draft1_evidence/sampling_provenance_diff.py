"""W-v9a item 5 (zero solves, read only): the sampling code behind the archived scenario CSVs, at the code versions
that generated them, against HEAD.

For every revision below, the source of each named function / class is extracted with ast from
``git show <rev>:<file>`` and compared, as text, with the same function at HEAD; a unified diff is printed for any
difference. Nothing is imported from the project and nothing is executed.

Revisions (each read from a committed record, never typed from memory; the record path is printed beside it):
  instance build of the 3 x 3 scenario-set instance and of the expected-profile instance  (instance_record.json,
      ev_instance_record.json, build_instances.json: git_head)
  the scenario-set evaluations (sp2x launchers: git_head; clone export provenance: export_commit)
  every build of the inputs part (inputs .. inputs_v6 provenance.json: git_head) -- the writer that produced the
      archived S1-S3 scenario CSVs through production's read of the instances

Usage: python sampling_provenance_diff.py > sampling_provenance_diff.txt
"""
import ast
import difflib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path('/Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation')
INST = 'data/SRP1/Results/P515S56/instances_v1'
SP2X = 'data/SRP1/Results/P515S56/sp2x_v1'
PARTS = 'manuscript_review/supplement_v6_build/parts'

# primary: the functions named in the task; secondary: their callers / helpers (reported, not part of the verdict
# unless they differ in a sampling line)
PRIMARY = {
    'network_data.py': ['_read_network_base_profiles', '_generate_operational_scenarios',
                        'generate_consumption_profiles', 'generate_res_generation_profiles',
                        'generate_flexibility_profiles'],
    'network.py': ['_update_network_with_operational_data'],
    'shared_resources_planning.py': ['_read_market_data_from_file', '_read_market_base_profiles',
                                     '_generate_market_price_scenarios',
                                     '_generate_market_price_scenarios_per_type'],
    'helper_functions.py': ['derive_random_seed', 'CustomGaussianKDE'],
}
SECONDARY = {
    'shared_resources_planning.py': ['_read_planning_problem', '_compute_scenario_metadata'],
}


def git(*a):
    r = subprocess.run(['git', *a], cwd=REPO, capture_output=True)
    if r.returncode:
        raise RuntimeError(f'git {a}: {r.stderr.decode()}')
    return r.stdout.decode('utf-8')


def jval(rel, key):
    d = json.loads((REPO / rel).read_text(encoding='utf-8'))
    for k in key.strip('/').split('/'):
        d = d[k]
    return d


def defs(src):
    tree = ast.parse(src)
    lines = src.split('\n')
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            out[node.name] = ('\n'.join(lines[start - 1:node.end_lineno]), start, node.end_lineno)
    return out


def main():
    revs = []
    for rel in (f'{INST}/instance_record.json', f'{INST}/ev_instance_record.json', f'{INST}/build_instances.json'):
        revs.append((jval(rel, '/git_head'), f'{rel} /git_head'))
    for name in ('s56sp2x_v2_x0', 's56sp2x_v2_n5_y2030_p1_e4', 's56sp2x_v2_n7_y2025_p0_25_e1'):
        rel = f'{SP2X}/{name}_launcher.json'
        revs.append((jval(rel, '/git_head'), f'{rel} /git_head'))
    for name in ('clone_6b73641b_EXPORT_PROVENANCE.json', 'clone_e6170060_EXPORT_PROVENANCE.json'):
        rel = f'{SP2X}/{name}'
        revs.append((jval(rel, '/export_commit'), f'{rel} /export_commit'))
    for p in ('inputs', 'inputs_v2', 'inputs_v3', 'inputs_v4', 'inputs_v5', 'inputs_v6'):
        rel = f'{PARTS}/{p}/provenance.json'
        revs.append((jval(rel, '/git_head'), f'{rel} /git_head'))
    head = git('rev-parse', 'HEAD').strip()
    print(f'# HEAD {head}')
    print('# revisions (record -> commit):')
    for r, src in revs:
        print(f'#   {r}  <- {src}')
    uniq = sorted({r for r, _ in revs}, key=lambda r: git('log', '-1', '--format=%ct', r).strip())
    files = sorted(set(PRIMARY) | set(SECONDARY))
    at_head = {f: defs(git('show', f'HEAD:{f}')) for f in files}
    n_primary_diff = 0
    for kind, table in (('PRIMARY', PRIMARY), ('SECONDARY', SECONDARY)):
        print(f'\n## {kind}')
        for f in sorted(table):
            for name in table[f]:
                h_src, h0, h1 = at_head[f][name]
                print(f'- {f}:{name} (HEAD lines {h0}-{h1})')
                for r in uniq:
                    d = defs(git('show', f'{r}:{f}'))
                    if name not in d:
                        print(f'    {r[:10]}  ABSENT')
                        n_primary_diff += kind == 'PRIMARY'
                        continue
                    src, a0, a1 = d[name]
                    if src == h_src:
                        print(f'    {r[:10]}  identical (lines {a0}-{a1})')
                    else:
                        n_primary_diff += kind == 'PRIMARY'
                        print(f'    {r[:10]}  DIFFERENT (lines {a0}-{a1})')
                        for ln in difflib.unified_diff(src.split('\n'), h_src.split('\n'), f'{r[:10]}:{f}:{name}',
                                                       f'HEAD:{f}:{name}', lineterm='', n=1):
                            print('      ' + ln)
    print(f'\n# file-level history since the oldest revision ({uniq[0][:10]}) for the four files:')
    print(git('log', '--format=%h %ad %s', '--date=short', f'{uniq[0]}..HEAD', '--', *files).rstrip() or '# (none)')
    print(f'\nVERDICT primary functions: {"IDENTICAL at every revision" if n_primary_diff == 0 else f"{n_primary_diff} DIFFERENCES"}')
    return 0 if n_primary_diff == 0 else 2


if __name__ == '__main__':
    sys.exit(main())
