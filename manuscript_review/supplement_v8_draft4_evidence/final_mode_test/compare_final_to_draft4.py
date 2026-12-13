"""W-v8f (zero solves): the FINAL mode of gen_supplement.py (--v8-final-at 31667b4, built into scratch) against the
committed draft 4 (supplement_v8_draft4_31667b4, parts results_v7, map in supplement_v8_draft4_evidence). The final
must equal draft 4 apart from the location-status string (record, results provenance), the wording that states the
status ("The locations in the paper are provisional." in the Table S12 caption; "(provisional)" in the where_in_paper
column description, hence README.md, SHA256SUMS.txt, the zip, the PDF and the TeX logs) and the record fields.
Usage: python compare_final_to_draft4.py SCRATCH_FINAL_DIR SCRATCH_FINAL_EVIDENCE_DIR > final_vs_draft4.txt
Exit 0 when every difference is one of the declared kinds."""
import difflib, hashlib, io, json, sys, zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
MR = REPO / 'manuscript_review'
D4 = MR / 'supplement_v8_draft4_31667b4'
R7 = MR / 'supplement_v6_build' / 'parts' / 'results_v7'
M4 = MR / 'supplement_v8_draft4_evidence' / 's12_location_map_v7_to_v8.csv'
CAPTION = 'The locations in the paper are provisional.'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def leaves(o, p=''):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, f'{p}/{k}')
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, f'{p}/{i}')
    else:
        yield p, o


def jdiff(a, b):
    la, lb = dict(leaves(a)), dict(leaves(b))
    return sorted(k for k in set(la) | set(lb) if la.get(k, '<absent>') != lb.get(k, '<absent>'))


def tdiff(a, b):
    return [ln for ln in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm='', n=0)
            if ln[:1] in '+-' and not ln.startswith(('+++', '---'))]


def main(fin, ev):
    fin, ev = Path(fin), Path(ev)
    out, bad = [], []
    rec_f = json.loads((fin / 'supplement_v8_record.json').read_text())
    rec_d = json.loads((D4 / 'supplement_v8_draft4_31667b4_record.json').read_text())
    # (1) every file of the build directory except the record and the copied part
    files_f = sorted(str(p.relative_to(fin)) for p in fin.rglob('*') if p.is_file() and 'parts' not in p.parts)
    files_d = sorted(str(p.relative_to(D4)) for p in D4.rglob('*') if p.is_file())
    zf = [f for f in files_f if f.endswith('.zip')][0]
    zd = [f for f in files_d if f.endswith('.zip')][0]
    norm = lambda fs, z, r: sorted(x for x in fs if x not in (z, r, 'gen_launch.log', 'SHA256_INVENTORY.txt'))  # noqa
    sf, sd_ = norm(files_f, zf, 'supplement_v8_record.json'), norm(files_d, zd, 'supplement_v8_draft4_31667b4_record.json')
    out.append(f'# build files (record, zip, launch log, inventory excepted): sets equal {sf == sd_}')
    if sf != sd_:
        bad.append(['file sets', sf, sd_])
    allowed_bin = {'supplement.pdf', 'logs/supplement.log', 'logs/supplement.aux', 'logs/tectonic_stdout.log'}
    for f in sf:
        a, b = (fin / f).read_bytes(), (D4 / f).read_bytes()
        if a == b:
            out.append(f'identical {f}')
            continue
        if f == 's8.tex':
            d = tdiff(b.decode(), a.decode())
            ok = len(d) == 2 and d[0].startswith('-') and d[1].startswith('+') and \
                d[0][1:].replace(' ' + CAPTION, '') == d[1][1:]
            out.append(f'DIFFERENT s8.tex (the caption sentence "{CAPTION}" only: {ok}) {d if not ok else ""}')
            if not ok:
                bad.append(['s8.tex', d])
        elif f in allowed_bin:
            out.append(f'DIFFERENT {f} (declared: PDF / TeX logs of the changed caption)')
        else:
            out.append(f'DIFFERENT {f} (NOT declared)')
            bad.append(['undeclared', f])
    # (2) the zip: CSVs identical; README one line; SHA256SUMS accordingly
    with zipfile.ZipFile(fin / zf) as z1, zipfile.ZipFile(D4 / zd) as z2:
        m1 = {n: z1.read(n) for n in z1.namelist()}
        m2 = {n: z2.read(n) for n in z2.namelist()}
    out.append(f'# zip {zf} ({sha((fin / zf).read_bytes())[:8]}) vs {zd} ({sha((D4 / zd).read_bytes())[:8]}): members '
               f'equal {sorted(m1) == sorted(m2)}')
    for n in sorted(set(m1) | set(m2)):
        if m1.get(n) == m2.get(n):
            out.append(f'identical zip:{n}')
        elif n == 'README.md':
            d = tdiff(m2[n].decode(), m1[n].decode())
            ok = len(d) == 2 and d[0].startswith('-| `where_in_paper`') and \
                d[0][1:].replace(' (provisional)', '') == d[1][1:]
            out.append(f'DIFFERENT zip:README.md (the where_in_paper description without "(provisional)" only: {ok}) '
                       f'{d}')
            if not ok:
                bad.append(['README', d])
        elif n == 'SHA256SUMS.txt':
            d = tdiff(m2[n].decode(), m1[n].decode())
            ok = len(d) == 2 and all(ln.endswith('README.md') for ln in d)
            out.append(f'DIFFERENT zip:SHA256SUMS.txt (the README line only: {ok})')
            if not ok:
                bad.append(['SHA256SUMS', d])
        else:
            out.append(f'DIFFERENT zip:{n} (NOT declared)')
            bad.append(['zip', n])
    # (3) the results part built in the final run against results_v7
    pf = fin / 'parts' / 'results'
    fp = sorted(str(p.relative_to(pf)) for p in pf.rglob('*') if p.is_file() and 'logs' not in p.parts)
    fr = sorted(str(p.relative_to(R7)) for p in R7.rglob('*') if p.is_file() and 'logs' not in p.parts)
    out.append(f'# parts/results (final run) vs results_v7: file sets equal {fp == fr}')
    for f in fp:
        a, b = (pf / f).read_bytes(), (R7 / f).read_bytes()
        if a == b:
            out.append(f'identical part:{f}')
        elif f == 's8.tex':
            d = tdiff(b.decode(), a.decode())
            ok = len(d) == 2 and d[0][1:].replace(' ' + CAPTION, '') == d[1][1:]
            out.append(f'DIFFERENT part:s8.tex (caption sentence only: {ok})')
            if not ok:
                bad.append(['part s8', d])
        elif f.endswith('.json'):
            dl = jdiff(json.loads(b), json.loads(a))
            out.append(f'DIFFERENT part:{f}: {len(dl)} JSON leaves {dl}')
        else:
            out.append(f'DIFFERENT part:{f} (NOT declared)')
            bad.append(['part', f])
    # (4) the location map
    mf = (ev / 's12_location_map_v7_to_v8.csv').read_bytes()
    out.append(f'# location map: final {sha(mf)[:8]} vs draft 4 {sha(M4.read_bytes())[:8]}: identical {mf == M4.read_bytes()}')
    if mf != M4.read_bytes():
        bad.append(['location map'])
    # (5) the record: the declared fields
    dl = jdiff(rec_d, rec_f)
    tops = sorted({k.split('/')[1] for k in dl})
    out.append(f'# record: {len(dl)} leaves differ, top-level fields {tops}')
    out.append(f'record location_column_status: draft 4 {rec_d["location_column_status"]!r} -> final '
               f'{rec_f["location_column_status"]!r}; draft {rec_d["draft"]} -> {rec_f["draft"]}; predecessor equal '
               f'{rec_d["predecessor"] == rec_f["predecessor"]}; superseded drafts '
               f'{[d["draft"] for d in rec_f["superseded_drafts"]]}; final {rec_f.get("final")}')
    for k in dl:
        out.append(f'record leaf {k}')
    if not (rec_f['location_column_status'] == 'final — Overleaf 31667b4' and rec_f['draft'] is False and
            rec_d['predecessor'] == rec_f['predecessor'] and
            [d['draft'] for d in rec_f['superseded_drafts']] == [1, 2, 3, 4]):
        bad.append(['record'])
    out.append(f'# VERDICT: {"PASS" if not bad else "FAIL"} -- undeclared differences {bad}')
    print('\n'.join(out))
    return 0 if not bad else 3


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2]))
