"""W-v9f (from the W-v9e tool): write the location map s12_location_map_draft2_final.csv (zero solves, read only
otherwise) to OUT_PATH (argument 2; the repository file is replaced by the caller only after comparison).
W-v9f change: the CSV column location_csv uses the tilde style "Table~S<n>" (Planner ruling, TASKS 93b00e14).
Source: the committed audited map of W-v9c (supplement_v9_s12_location_audit_43f4a56/
s12_location_map_draft2_audited.csv, 7e9d72c2), its column audited_tex, with the author rulings of 2026-12-19
(TASKS.md, "Supplement v9 -- stage 2", "Author rulings"):
  D23-D26 -> Table~\\ref{tab:supp-savings-period-season}; Tables~6, C.2     (author: "Table~S13; Tables~6, C.2")
  D53-D57 -> Supporting data (Table~\\ref{tab:supp-record-costs})          (author: "Supporting data (Table~S9)")
  D69-D71 -> 4.5, App.~B.2, Table~B.1
Columns: no, location_v8 (= v8 where_in_paper), location_audited (= audited_tex), location (LaTeX cell of Table S12),
location_csv (where_in_paper of the S8 CSV: location with every Table~\\ref{label} written "Table~S<n>", n from the
.aux of the committed supplement v9 draft 1, whose numbering is v8's), basis, source, source_sha256.
Usage: python -I make_final_map.py REPO OUT_PATH
"""
import csv, hashlib, io, os, re, sys
REPO = sys.argv[1]
SRC = 'manuscript_review/supplement_v9_s12_location_audit_43f4a56/s12_location_map_draft2_audited.csv'
OUT = 'manuscript_review/supplement_v9_build/s12_location_map_draft2_final.csv'
AUX = 'manuscript_review/supplement_v9_draft1_43f4a56/logs/supplement.aux'
V8 = 'manuscript_review/supplement_v8/parts/results/csv/S8_pairwise_comparisons.csv'
RULING = 'author ruling 2026-12-19 (TASKS.md, Supplement v9 stage 2)'
# S12 reference form = candidate B {\\let\\bfseries\\relax\\ref{label}} (Planner ruling on the W-v9e review, TASKS 93b00e14).
REF = '{\\let\\bfseries\\relax\\ref{%s}}'
OVR = {**{f'D{i}': 'Table~' + REF % 'tab:supp-savings-period-season' + '; Tables~6, C.2' for i in (23, 24, 25, 26)},
       **{f'D{i}': 'Supporting data (Table~' + REF % 'tab:supp-record-costs' + ')' for i in (53, 54, 55, 56, 57)},
       **{f'D{i}': '4.5, App.~B.2, Table~B.1' for i in (69, 70, 71)}}
sb = open(os.path.join(REPO, SRC), 'rb').read()
ssha = hashlib.sha256(sb).hexdigest()
assert ssha == 'e893f664e8664c7730eee9b1592956aa885e4ea30deb9d1760e2ad6f9930cc68', ssha
rows = list(csv.DictReader(io.StringIO(sb.decode('utf-8'))))
v8 = list(csv.DictReader(open(os.path.join(REPO, V8), encoding='utf-8')))
assert [r['id'] for r in rows] == [r['no'] for r in v8] == [f'D{i}' for i in range(1, 101)]
assert all(r['v8_tex'] == s['where_in_paper'] for r, s in zip(rows, v8))
aux = {m.group(1): m.group(2) for m in re.finditer(r'^\\newlabel\{([^}]*)\}\{\{([^}]*)\}',
                                                     open(os.path.join(REPO, AUX), encoding='utf-8').read(), re.M)}


def to_csv(tex):
    out = re.sub(r'Table~\{\\let\\bfseries\\relax\\ref\{([^}]+)\}\}', lambda m: 'Table~' + aux[m.group(1)], tex)
    assert '\\ref' not in out
    return out


assert to_csv(OVR['D23']) == 'Table~S13; Tables~6, C.2' and to_csv(OVR['D53']) == 'Supporting data (Table~S9)'
OUT_PATH = sys.argv[2]
assert not os.path.exists(OUT_PATH)
buf = io.StringIO()
w = csv.writer(buf, lineterminator='\n')
w.writerow(['no', 'location_v8', 'location_audited', 'location', 'location_csv', 'basis', 'source', 'source_sha256'])
for r in rows:
    loc = OVR.get(r['id'], r['audited_tex'])
    assert loc and loc == loc.strip()
    w.writerow([r['id'], r['v8_tex'], r['audited_tex'], loc, to_csv(loc),
                RULING if r['id'] in OVR else 'audited (W-v9c)', SRC, ssha])
with open(OUT_PATH, 'x', encoding='utf-8', newline='') as h:
    h.write(buf.getvalue())
print('wrote', OUT_PATH, 'for', OUT, hashlib.sha256(buf.getvalue().encode()).hexdigest(), 'source', SRC, ssha, 'rows', len(rows),
      'overrides', sorted(OVR, key=lambda k: int(k[1:])),
      'location != v8', sum(OVR.get(r['id'], r['audited_tex']) != r['v8_tex'] for r in rows),
      'location != audited', sum(OVR.get(r['id'], r['audited_tex']) != r['audited_tex'] for r in rows))
