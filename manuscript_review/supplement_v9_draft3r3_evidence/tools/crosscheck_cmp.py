"""W-v9k: comparison of the outputs of the proposal's three scripts (run with python -I from empty scratch directories;
stdout/stderr in proposal_scripts/) with the archive and the proposal. Reads files only; imports nothing from the proposal.
Usage: python -I crosscheck_cmp.py PROPOSAL_DIR R3_ARCHIVE_DIR PROPOSAL_SCRIPTS_EVIDENCE_DIR"""
import csv, hashlib, sys
from pathlib import Path

prop, arc, ev = (Path(a) for a in sys.argv[1:4])


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(p):
    with open(p, newline='', encoding='utf-8-sig') as f:
        return list(csv.reader(f))


out = []
ext, pcsv, acsv = ev / 'extract_inputs_output_S8_comparison_inputs.csv', prop / 'S8_comparison_inputs.csv', arc / 'S8_comparison_inputs.csv'
out.append(f'extract_inputs.py output sha256 {sha(ext)}; proposal CSV {sha(pcsv)}; archive CSV {sha(acsv)}')
e, p, a = rows(ext), rows(pcsv), rows(acsv)
out.append(f'extract vs archive: rows equal {e == a} ({len(e) - 1} data rows); values equal (float) '
           f'{[(r[0], r[1], r[2], float(r[3])) for r in e[1:]] == [(r[0], r[1], r[2], float(r[3])) for r in a[1:]]}')
out.append(f'extract vs proposal: byte-identical {ext.read_bytes() == pcsv.read_bytes()}; rows equal {e == p}')
out.append('archive vs proposal: byte-identical %s; rows equal %s; archive == proposal with CRLF->LF %s'
           % (acsv.read_bytes() == pcsv.read_bytes(), a == p, pcsv.read_bytes().replace(b'\r\n', b'\n') == acsv.read_bytes()))
v = (ev / 'validate_sources.stdout.log').read_text()
out.append(f'validate_sources.py (root, unpacked rev-3 archive): stdout {len(v.splitlines())} lines; stderr '
           f'{(ev / "validate_sources.stderr.log").stat().st_size} bytes')
res = prop / 'results.csv'
for name, ref in (('reproduce', res), ('reproduce_with_csv_arg', res), ('reproduce_stage2rev3_archive', res),
                  ('reproduce_python3.14_noncanonical', res), ('reproduce_rev2_archive_only', prop / 'archive_only.csv')):
    o = ev / f'{name}.stdout.log'
    x, y = rows(o), rows(ref)
    diffs = [(r[0], r[2], s[2]) for r, s in zip(x[1:], y[1:]) if r != s]
    md = max((abs(float(r[2]) - float(s[2])) for r, s in zip(x[1:], y[1:])), default=0.0)
    out.append(f'{name}: vs {ref.name}: byte-identical {o.read_bytes() == ref.read_bytes()}; rows {len(x) - 1}; '
               f'archived column equal {[r[3] for r in x[1:]] == [s[3] for s in y[1:]]}; '
               f'max |reconstructed difference| {md!r}; differing rows {diffs}; stderr {(ev / f"{name}.stderr.log").stat().st_size} bytes')
    maxerr = max(float(r[4]) for r in x[1:])
    out.append(f'  {name}: max absolute_error column {maxerr!r}')
print('\n'.join(out))
