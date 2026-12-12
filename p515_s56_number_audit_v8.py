#!/usr/bin/env python
"""P5.15 S56 W-v8b -- independent number audit of the supplement v8 draft and of the manuscript at Overleaf 0094530.

ZERO SOLVES. SolveProfileGuard(permitted=()) is installed before any other project import and verified at exit
(verify(0)); pickle.load / loads / Unpickler are blocked for the whole run. No production module is imported.

Independence. The audit does NOT read the draft's verifier (manuscript_review/verify_supplement.py), its writers
(supp6_*.py, gen_supplement.py) or the draft record JSON. Every audited value is recomputed here from the primary
records: the evaluation directories (s56_cost_breakdown.json, component_levels_terminal.json, per_cycle_record.jsonl,
evaluation_record.json), the Part C evaluation (degr_ladder_n5_eval.json; numerical terms PR / A / G and k*), the
Table 5 completion evaluation (t5fill_eval.json; terms), the frozen derived records named by the planner (tables v5
cell sources, read at their *source* path and key, not at the tables.json value), the results-facts / accounting /
figures records, the coordination-benchmark reports, the Part C queue log and definitions.py. Text values are read
from the .tex files themselves (the draft parts and `git show 0094530:main.tex` of the read-only manuscript clone).

Rounding rule (every rounded item). The record value is scaled to the unit of the text and rounded with
Decimal(repr(x)).quantize(10^-nd, ROUND_HALF_UP), nd = the number of decimals written in the text. Verdicts:
  match     the rounded record value equals the text value (sign included, unless the item states 'magnitude');
  mismatch  it does not;
  boundary  the scaled record value lies within 1 % of one unit of the last written digit of a rounding midpoint
            (|x*10^nd - floor(x*10^nd) - 0.5| < 0.01): flagged, never passed, whatever the comparison gives;
  no-source no primary record was found for the value (listed with where it was looked for).
Bounds / claims (e.g. 'less than half', 'more than ten times', 'about 16 GB') are evaluated as stated in their item.

Output: --out (default data/SRP1/Results/P515S56/number_audit_v8_draft/): audit.json (one entry per value), audit.csv,
coverage of every numeric token in the audited regions, the Figure S2 data check, the carried-number sample, and the
positive control (a scratch copy of the draft part s9.tex and of main.tex with one value perturbed each, audited by
the same code; the run fails unless both perturbations are caught).
"""

import argparse
import csv
import hashlib
import io
import json
import os
import pickle
import random
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.chdir(REPO)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 W-v8b number audit (never solves)').install()
PICKLE_COUNTS = {'load': 0, 'loads': 0, 'Unpickler': 0}


def _blocked(kind):
    def f(*_a, **_k):
        PICKLE_COUNTS[kind] += 1
        raise RuntimeError(f'W-v8b: pickle.{kind} called -- no pickle loads are permitted')
    return f


pickle.load, pickle.loads, pickle.Unpickler = _blocked('load'), _blocked('loads'), _blocked('Unpickler')

P56 = 'data/SRP1/Results/P515S56'
CLONE = 'manuscript/6a67305f25e8348fb71380c3'
MS_COMMIT = '0094530'
DRAFT = 'manuscript_review/supplement_v8_draft_0094530'
V7DIR = 'manuscript_review/supplement_v7'
V8ZIP = f'{DRAFT}/SRP1_supplement_v8_draft_c05ebdab.zip'
V7ZIP = f'{V7DIR}/SRP1_supplement_v7_5982b57c.zip'
LOCMAP = 'manuscript_review/supplement_v8_evidence/s12_location_changes.csv'
SEED = 20261212
R_EUR = 10000.0
BAND_EUR = 3000.0

# ----------------------------------------------------------------------------------------------------------------
# record IO
# ----------------------------------------------------------------------------------------------------------------
READS = {}
_JCACHE = {}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def J(path):
    if path not in _JCACHE:
        with open(path) as f:
            _JCACHE[path] = json.load(f)
        READS[path] = sha(path)
    return _JCACHE[path]


def T(path):
    with open(path) as f:
        txt = f.read()
    READS[path] = sha(path)
    return txt


def ptr(doc, key_path):
    cur = doc
    for part in [p for p in key_path.split('/') if p != '']:
        m = re.fullmatch(r'(.*?)((?:\[\d+\])*)', part)
        name, idxs = m.group(1), m.group(2)
        if name:
            cur = cur[name]
        for i in re.findall(r'\[(\d+)\]', idxs):
            cur = cur[int(i)]
    return cur


def src(path, key):
    return {'path': path, 'sha256': READS.get(path) or sha(path), 'key': key}


def jsonl_tail(path, n):
    with open(path) as f:
        lines = [ln for ln in f if ln.strip()]
    READS[path] = sha(path)
    return [json.loads(ln) for ln in lines[-n:]], len(lines)


# ----------------------------------------------------------------------------------------------------------------
# evaluation directories (primary records)
# ----------------------------------------------------------------------------------------------------------------
EVD = {
    # base flexibility prices 1x (record level 2.0)
    'x0_1x': f'{P56}/pilot_ev_v1/launches/launch_001/evals/142a02890a1d630f_x0_i1',
    'n5_1x': f'{P56}/phase2x_ev_v2/launches/launch_006/evals/241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x',
    'n5p125_1x': f'{P56}/phase2x_ev_v2/launches/launch_007/evals/bda68ee7f6267b4d_n5_y2030_p1_25_e4__settled__ev_2x',
    'n9_1x': f'{P56}/t5fill_2x_v1/launches/launch_001/evals/b92981620947f762_n9_y2030_p1_e4__settled__ev_2x',
    'n7_1x': f'{P56}/pilot_ev_v1/launches/launch_001/evals/fe40736832cfbdba_unit_i1',
    'n5_notv_1x': f'{P56}/phase2x_notv_v1/launches/launch_001/evals/fc26835384f0c04b_n5_y2030_p1_e4__settled__ev_2x_notv',
    'n5p125_notv_1x': f'{P56}/phase2x_notv_v1/launches/launch_001/evals/03696562328a5f8a_n5_y2030_p1_25_e4__settled__ev_2x_notv',
    'pcA': f'{P56}/degr_ladder_n5_2x_v1/launches/launch_001/evals/c52b52b11d972308_n5_no_ageing',
    'pcB': f'{P56}/degr_ladder_n5_2x_v1/launches/launch_001/evals/83636293ff524c31_n5_cycling_only',
    'pcC': f'{P56}/degr_ladder_n5_2x_v1/launches/launch_001/evals/f52fb9e92cf7a4d8_n5_cycling_only_notv',
    'n7_noage_1x': f'{P56}/degr_ladder_2x_v1/launches/launch_001/evals/2885372a6cee37ef_unit_no_ageing',
    'n7_cyc_1x': f'{P56}/degr_ladder_2x_v1/launches/launch_001/evals/3e0720b9bf8e1e2e_unit_cycling_only',
    # 0.5x (record level 1.0)
    'x0_05': f'{P56}/phase1x_ev_v1/launches/launch_007/evals/cad9c4b0c8e61a8a_x0__settled__ev_1x',
    'n7_05': f'{P56}/phase1x_ev_v1/launches/launch_007/evals/353293e6343e38d7_n7_y2025_p0_25_e1__settled__ev_1x',
    'n5_05': f'{P56}/t5fill_1x_v1/launches/launch_001/evals/72ec9a5624e9fc8a_n5_y2030_p1_e4__settled__ev_1x',
    'n5p125_05': f'{P56}/t5fill_1x_v1/launches/launch_001/evals/118d66145bb44ea2_n5_y2030_p1_25_e4__settled__ev_1x',
    'n9_05': f'{P56}/t5fill_1x_v1/launches/launch_001/evals/f452fb0ac0d51f6a_n9_y2030_p1_e4__settled__ev_1x',
    'nb_n5_025_05_05': f'{P56}/phase1x_ev_confirm_v1/launches/launch_001/evals/af72b0a2fb3e9d46_n5_y2030_p0_25_e0_5__settled__ev_1x',
    'nb_n5_025_1_05': f'{P56}/phase1x_ev_confirm_v1/launches/launch_001/evals/4b39aafed6c5226b_n5_y2030_p0_25_e1__settled__ev_1x',
    'nb_n7_025_05_05': f'{P56}/phase1x_ev_confirm_v1/launches/launch_001/evals/4a76221e70e62c68_n7_y2030_p0_25_e0_5__settled__ev_1x',
    'nb_n9_025_05_05': f'{P56}/phase1x_ev_confirm_v1/launches/launch_001/evals/2a5222e4b895619f_n9_y2030_p0_25_e0_5__settled__ev_1x',
    'nb_n9_025_1_05': f'{P56}/phase1x_ev_confirm_v1/launches/launch_001/evals/4ad430e884333d53_n9_y2030_p0_25_e1__settled__ev_1x',
    # 0.75x (record level 1.5)
    'x0_075': f'{P56}/ladder_1p5x_v1/launches/launch_001/evals/c2129c3a1c88c764_x0__settled__ev_1p5x',
    'n7_075': f'{P56}/ladder_1p5x_v1/launches/launch_001/evals/e4a039e020416892_n7_y2025_p0_25_e1__settled__ev_1p5x',
    'n5_075': f'{P56}/ladder_1p5x_v1/launches/launch_001/evals/97c566bdd82ce67d_n5_y2030_p1_e4__settled__ev_1p5x',
    'n5p125_075': f'{P56}/ladder_1p5x_v1/launches/launch_001/evals/9da620c69a76cb21_n5_y2030_p1_25_e4__settled__ev_1p5x',
    'n9_075': f'{P56}/ladder_1p5x_v1/launches/launch_001/evals/d5cbc10e508a5d63_n9_y2030_p1_e4__settled__ev_1p5x',
    # 1.5x (record level 3.0)
    'x0_15': f'{P56}/ladder_3x_v1/launches/launch_001/evals/d0d1e73d329ddbb7_x0__settled__ev_3x',
    'n7_15': f'{P56}/ladder_3x_v1/launches/launch_001/evals/76531242d0d9a939_n7_y2025_p0_25_e1__settled__ev_3x',
    'n5_15': f'{P56}/ladder_3x_v1/launches/launch_001/evals/ca7e4b1e5a7c30df_n5_y2030_p1_e4__settled__ev_3x',
    'n5p125_15': f'{P56}/ladder_3x_v1/launches/launch_001/evals/f282d65ce7b9b3a1_n5_y2030_p1_25_e4__settled__ev_3x',
    'n9_15': f'{P56}/ladder_3x_v1/launches/launch_001/evals/d8ff1711a2ec0911_n9_y2030_p1_e4__settled__ev_3x',
    # scenario set, 1x
    'sp_x0': f'{P56}/sp2x_v1/campaign_s56sp2x_v2_x0/evals/b2e0028cc638bb44_x0_sp2x',
    'sp_n5': f'{P56}/sp2x_v1/campaign_s56sp2x_v2_n5_y2030_p1_e4/evals/14a5eaa4967780c4_n5_y2030_p1_e4_sp2x',
    'sp_n7': f'{P56}/sp2x_v1/campaign_s56sp2x_v2_n7_y2025_p0_25_e1/evals/8b2ac9681cd3d207_n7_y2025_p0_25_e1_sp2x',
}
EV = {}


def ev(name):
    """Primary quantities of one evaluation directory, read from its own files."""
    if name in EV:
        return EV[name]
    d = EVD[name]
    if not os.path.isdir(d):
        # the scenario-set eval dir names are matched by prefix (the key in the dir name is checked)
        raise FileNotFoundError(d)
    cbp, clp, pcp, erp = (f'{d}/s56_cost_breakdown.json', f'{d}/component_levels_terminal.json',
                          f'{d}/per_cycle_record.jsonl', f'{d}/evaluation_record.json')
    cb, cl, er = J(cbp), J(clp), J(erp)
    I, gross, TV = cb['investment_cost_eur'], cb['gross_operational_cost_eur'], cb['terminal_value_credit_eur']
    tv_in = er.get('s56_terminal_value_in_objective')
    tail, n_cycles = jsonl_tail(pcp, 10)
    Fser = [I + r['gross_operational_cost'] - r['terminal_salvage_value'] for r in tail]
    Gser = [I + r['gross_operational_cost'] for r in tail]
    blocks = cl['blocks']
    comp = {}
    for bk, b in blocks.items():
        comp[bk] = {'kind': b['kind'], 'node': b['node_id'], 'year': b['year'], 'day': b['day'],
                    'flex': b['weighted']['flexibility_cost_internal'], 'gen': b['weighted']['generation_cost'],
                    'det': b['weighted']['detector_penalty_total']}
    out = {
        'dir': d, 'I': I, 'gross': gross, 'TV': TV, 'total_cb': cb['total_planning_cost_eur'], 'tv_in_objective': tv_in,
        'F': (I + gross - TV) if tv_in is not False else (I + gross), 'F_with_tv_formula': I + gross - TV,
        'F_noTV': I + gross, 'nu': max(Fser) - min(Fser), 'nu_noTV': max(Gser) - min(Gser),
        'cycles_in_per_cycle_record': n_cycles, 'last_cycle': tail[-1]['cycle'], 'comp': comp,
        'pct': cb.get('per_cohort_throughput'), 'flex_mult': er.get('flex_price_multiplier'),
        'flex_mult_cb': (cb.get('flex_price_split_readback') or {}).get('flex_price_multiplier'),
        'cycles_run': er.get('cycles_run'), 'child_s': (er.get('wall_time_s') or {}).get('child_process_s'),
        'candidate': er.get('candidate_canonical'), 'label': er.get('candidate_label'),
        'cb_src': src(cbp, '/'), 'cl_src': src(clp, '/blocks/*/weighted'), 'pc_src': src(pcp, 'last 10 lines'),
        'er_src': src(erp, '/'),
    }
    EV[name] = out
    return out


def comp_sum(e, kind, field, node=None, year=None, day=None):
    s = 0.0
    for b in e['comp'].values():
        if b['kind'] != kind:
            continue
        if node is not None and str(b['node']) != str(node):
            continue
        if year is not None and str(b['year']) != str(year):
            continue
        if day is not None and b['day'] != day:
            continue
        s += b[field]
    return s


# ----------------------------------------------------------------------------------------------------------------
# rounding / verdicts
# ----------------------------------------------------------------------------------------------------------------
def q(x, nd):
    return Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)


def boundary_distance(x, nd):
    """distance (in units of the last written digit) of x from the nearest rounding midpoint"""
    y = Decimal(repr(float(x))) * (Decimal(10) ** nd)
    frac = abs(y) - int(abs(y))
    return float(abs(frac - Decimal('0.5')))


BOUNDARY_TOL = 0.01


# ----------------------------------------------------------------------------------------------------------------
# tex reading
# ----------------------------------------------------------------------------------------------------------------
NUM_RE = re.compile(r'(?<![A-Za-z0-9_\\.\-])(\d{1,3}(?:\\,\d{3})+|\d+)(\.\d+)?')


def tokens(text, start=0, end=None):
    end = len(text) if end is None else end
    out = []
    for m in NUM_RE.finditer(text, start, end):
        s, e = m.start(), m.end()
        pre = text[max(0, s - 4):s]
        sign = ''
        if pre.endswith('$-$') or pre.endswith('$-'):
            sign = '-'
        elif pre.endswith('$+$') or pre.endswith('$+') or (pre.endswith('+')):
            sign = '+'
        raw = m.group(0)
        val = Decimal(raw.replace('\\,', ''))
        if sign == '-':
            val = -val
        nd = len(m.group(2)) - 1 if m.group(2) else 0
        out.append({'start': s, 'end': e, 'raw': raw, 'sign': sign, 'value': val, 'nd': nd})
    return out


# The sign-detection regex above excludes a token preceded by '-' (so '2.0--2.7' and '10^{-7}' are not read as
# negatives); '$-238.5$' is matched because the lookbehind is on the character before the digit, which there is '-':
# handle that case explicitly.
NUM_RE2 = re.compile(r'(?<![A-Za-z0-9_\\.])(\d{1,3}(?:\\,\d{3})+|\d+)(\.\d+)?')


def tokens2(text, start=0, end=None):
    end = len(text) if end is None else end
    out = []
    for m in NUM_RE2.finditer(text, start, end):
        s, e = m.start(), m.end()
        pre = text[max(0, s - 4):s]
        if pre.endswith('-') and not (pre.endswith('$-') or pre.endswith('$-$')):
            # '2.0--2.7', '2030--2034', '{-7}' ... : the hyphen is a range dash or an exponent sign, not a value sign
            if not pre.endswith('{-'):
                sign = ''
            else:
                sign = '-'
        elif pre.endswith('$-$') or pre.endswith('$-'):
            sign = '-'
        elif pre.endswith('+'):
            sign = '+'
        else:
            sign = ''
        raw = m.group(0)
        val = Decimal(raw.replace('\\,', ''))
        if sign == '-':
            val = -val
        nd = len(m.group(2)) - 1 if m.group(2) else 0
        out.append({'start': s, 'end': e, 'raw': (sign if sign == '-' else '') + raw, 'sign': sign, 'value': val,
                    'nd': nd})
    return out


class Doc:
    def __init__(self, name, text, path_label):
        self.name, self.text, self.path_label = name, text, path_label
        self.regions = {}
        self.claimed = []   # (start, end, item id)

    def line_of(self, pos):
        return self.text.count('\n', 0, pos) + 1

    def add_region(self, rid, start_marker, end_marker, start_occ=0, label_back_to=None):
        t = self.text
        if label_back_to:
            # region = the float containing a label: from the preceding \begin{label_back_to} to the next \end{...}
            li = t.index(start_marker)
            s = t.rindex('\\begin{' + label_back_to + '}', 0, li)
            e = t.index('\\end{' + label_back_to + '}', li) + len('\\end{' + label_back_to + '}')
        else:
            s = -1
            for _ in range(start_occ + 1):
                s = t.index(start_marker, s + 1)
            e = t.index(end_marker, s + len(start_marker))
        self.regions[rid] = (s, e)

    def find(self, rid, anchor, occ=0):
        s, e = self.regions[rid]
        hits = [m.start() for m in re.finditer(re.escape(anchor), self.text[s:e])]
        if occ == 'unique':
            if len(hits) != 1:
                raise KeyError(f'{self.name}:{rid}: anchor {anchor!r} occurs {len(hits)} times')
            return s + hits[0]
        if len(hits) <= occ:
            raise KeyError(f'{self.name}:{rid}: anchor {anchor!r} occurrence {occ} not found ({len(hits)} hits)')
        return s + hits[occ]

    def token_after(self, rid, anchor, k=0, occ='unique'):
        p = self.find(rid, anchor, occ) + len(anchor)
        s, e = self.regions[rid]
        toks = tokens2(self.text, p, e)
        if len(toks) <= k:
            raise KeyError(f'{self.name}:{rid}: fewer than {k + 1} numeric tokens after {anchor!r}')
        return toks[k]

    def row_cells(self, rid, row_prefix):
        """cells of the table row whose line starts with row_prefix (split on unescaped &, up to the row end \\\\)"""
        s, e = self.regions[rid]
        hits = [m.start() for m in re.finditer(r'(?m)^[ \t]*' + re.escape(row_prefix), self.text[s:e])]
        if len(hits) != 1:
            raise KeyError(f'{self.name}:{rid}: row {row_prefix!r} occurs {len(hits)} times')
        p = s + hits[0]
        endp = self.text.index('\\\\', p)
        cells, cs = [], p
        for m in re.finditer(r'(?<!\\)&', self.text[p:endp]):
            cells.append((cs, p + m.start()))
            cs = p + m.end()
        cells.append((cs, endp))
        return cells

    def cell_text(self, span):
        return self.text[span[0]:span[1]]


def strip_tex(s):
    s = re.sub(r'\\textcolor\{[^}]*\}\{', '', s)
    s = s.replace('\\&', '&').replace('}', '').replace('{', '').replace('$', '').replace('\\,', '').replace('~', ' ')
    s = re.sub(r'\^\\text[a-z]*', '', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


# ----------------------------------------------------------------------------------------------------------------
# audit items
# ----------------------------------------------------------------------------------------------------------------
ITEMS = []


def add(obj, doc, rid, iid, location, tok, rec, sources, scale=1.0, sign=1.0, rule=None, note=None, magnitude=False,
        nd=None, rec_display=None):
    """One audited numeric value. tok: token dict from the text; rec: record value in the record's unit (EUR, MWh,
    fraction ...); scale: divide the record value by this to reach the unit of the text; sign: multiply first."""
    entry = {'id': iid, 'object': obj, 'region': rid, 'location': location, 'line': doc.line_of(tok['start']),
             'text_value': tok['raw'], 'sources': sources, 'note': note}
    doc.claimed.append((tok['start'], tok['end'], iid))
    if rec is None:
        entry.update(verdict='no-source', record_value=None, rounding_rule=rule or 'n/a')
        ITEMS.append(entry)
        return entry
    nd = tok['nd'] if nd is None else nd
    x = sign * rec / scale
    rq = q(x, nd)
    tv = tok['value']
    if magnitude:
        rq, tv = abs(rq), abs(tv)
    bd = boundary_distance(x, nd)
    eq = (rq == tv)
    verdict = 'boundary' if bd < BOUNDARY_TOL else ('match' if eq else 'mismatch')
    entry.update(record_value=rec, record_scaled=x, record_rounded=str(rq), text_equals_rounded=eq,
                 boundary_distance_units=round(bd, 6), verdict=verdict,
                 rounding_rule=rule or f'ROUND_HALF_UP to {nd} dp of record x {sign:+g} / {scale:g}'
                 + ('; magnitude compared' if magnitude else ''))
    if rec_display is not None:
        entry['record_display'] = rec_display
    ITEMS.append(entry)
    return entry


def add_claim(obj, doc, rid, iid, location, span, text_value, holds, record_detail, sources, rule, note=None):
    entry = {'id': iid, 'object': obj, 'region': rid, 'location': location, 'line': doc.line_of(span[0]),
             'text_value': text_value, 'record_value': record_detail, 'sources': sources, 'rounding_rule': rule,
             'verdict': 'match' if holds else ('no-source' if holds is None else 'mismatch'), 'note': note}
    doc.claimed.append((span[0], span[1], iid))
    ITEMS.append(entry)
    return entry


def add_string(obj, doc, rid, iid, location, span, expected, sources, rule, note=None):
    txt = strip_tex(doc.cell_text(span))
    entry = {'id': iid, 'object': obj, 'region': rid, 'location': location, 'line': doc.line_of(span[0]),
             'text_value': txt, 'record_value': expected, 'sources': sources, 'rounding_rule': rule,
             'verdict': 'match' if txt == expected else 'mismatch', 'note': note}
    for t in tokens2(doc.text, span[0], span[1]):
        doc.claimed.append((t['start'], t['end'], iid))
    ITEMS.append(entry)
    return entry


def descriptor(doc, rid, anchor, k_list, reason, occ='unique'):
    """numeric tokens that name things (plan descriptors, period labels, price-level labels, rule constants written
    in a definition) rather than report a value; recorded in the coverage list with the reason"""
    s, e = doc.regions[rid]
    if occ == 'unique':
        hits = [s + m.start() for m in re.finditer(re.escape(anchor), doc.text[s:e])]
    else:
        hits = [doc.find(rid, anchor, occ)]
    if not hits:
        DESCRIPTOR_MISSES.append({'doc': doc.name, 'region': rid, 'anchor': anchor})
    for h in hits:
        toks = tokens2(doc.text, h + len(anchor), e)
        for k in k_list:
            t = toks[k]
            DESCRIPTORS.append({'doc': doc.name, 'region': rid, 'line': doc.line_of(t['start']), 'token': t['raw'],
                                'anchor': anchor, 'reason': reason})
            doc.claimed.append((t['start'], t['end'], 'descriptor'))


DESCRIPTORS = []
DESCRIPTOR_MISSES = []
ANCHOR_ERRORS = []


def safe(fn):
    def w(*a, **k):
        try:
            return fn(*a, **k)
        except (KeyError, IndexError, ValueError, AttributeError) as ex:
            ANCHOR_ERRORS.append({'call': fn.__name__, 'args': [str(x)[:80] for x in a[:4]], 'error': repr(ex)})
            return None
    w.__name__ = fn.__name__
    return w


descriptor = safe(descriptor)


# ----------------------------------------------------------------------------------------------------------------
# classification of a difference (paper / supplement S8 wording)
# ----------------------------------------------------------------------------------------------------------------
def report_class(dF, V, A_sum, gates_ok):
    if abs(dF) < R_EUR:
        return 'not significant (indistinguishable)'
    if abs(dF) <= R_EUR + BAND_EUR or V > R_EUR / 4 or A_sum > R_EUR / 2 or not gates_ok:
        return 'not significant (unresolved)'
    return 'improvement' if dF < 0 else 'worse'


def resolved_class(d, V, gates_ok):
    if abs(d) < R_EUR:
        return 'not significant (indistinguishable)'
    if abs(d) >= R_EUR + BAND_EUR and V <= R_EUR / 4 and gates_ok:
        return 'resolved'
    return 'not significant (unresolved)'


def vpair(a, b, no_credit=False):
    Sa = a['nu_noTV'] if no_credit else a['nu']
    Sb = b['nu_noTV'] if no_credit else b['nu']
    return Sa + Sb + abs(a['PR'] - b['PR']) + a['G'] + b['G']


# ----------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=f'{P56}/number_audit_v8_draft')
    ap.add_argument('--draft-dir', default=DRAFT)
    ap.add_argument('--manuscript-tex', default=None, help='path of a main.tex copy (default: git show 0094530)')
    ap.add_argument('--no-positive-control', action='store_true')
    ap.add_argument('--inner', action='store_true', help=argparse.SUPPRESS)
    args = ap.parse_args()
    started = datetime.now(timezone.utc).isoformat()
    result = run_audit(args.draft_dir, args.manuscript_tex)
    if args.inner:
        print(json.dumps({'counts': result['counts'], 'non_match': [
            {k: i.get(k) for k in ('id', 'location', 'text_value', 'record_rounded', 'verdict')}
            for i in result['items'] if i['verdict'] != 'match']}))
        fails = GUARD.verify(0)
        sys.exit(1 if fails else 0)
    pc = None if args.no_positive_control else positive_control()
    fails = GUARD.verify(0)
    result.update({
        'schema': 'p515_s56_number_audit_v8_v1', 'script': os.path.basename(__file__), 'script_sha256': sha(__file__),
        'git_head': subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip(),
        'interpreter': sys.executable, 'started_utc': started, 'finished_utc': datetime.now(timezone.utc).isoformat(),
        'positive_control': pc, 'guard': {'counts': GUARD.counts, 'verify_0': fails}, 'pickle_counts': PICKLE_COUNTS,
        'solve_claim': 'zero solves: SolveProfileGuard(permitted=()) installed before any other project import, '
                       'verify(0) at exit; pickle load/loads/Unpickler blocked; no production module imported',
        'reads': {p: READS[p] for p in sorted(READS)},
    })
    os.makedirs(args.out, exist_ok=True)
    with open(f'{args.out}/audit.json', 'w') as f:
        json.dump(result, f, indent=1, default=str)
    with open(f'{args.out}/audit.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'object', 'region', 'line', 'location', 'text_value', 'record_value', 'record_rounded',
                    'verdict', 'rounding_rule', 'source_path', 'source_sha256', 'source_key', 'note'])
        for it in result['items']:
            s0 = (it.get('sources') or [{}])
            w.writerow([it['id'], it['object'], it['region'], it.get('line'), it['location'], it['text_value'],
                        json.dumps(it.get('record_value'), default=str) if not isinstance(it.get('record_value'), float)
                        else repr(it['record_value']), it.get('record_rounded', ''), it['verdict'],
                        it.get('rounding_rule'), ' | '.join(str(s.get('path')) for s in s0),
                        ' | '.join(str(s.get('sha256'))[:16] for s in s0),
                        ' | '.join(str(s.get('key')) for s in s0), it.get('note') or ''])
    print(json.dumps({'counts': result['counts'], 'coverage_unclaimed': len(result['coverage']['unclaimed']), 'anchor_errors': len(result['coverage']['anchor_errors']),
                      'positive_control_ok': (pc or {}).get('ok'), 'guard_verify_0': fails}, indent=1))
    if fails or (pc is not None and not pc.get('ok')) or result['coverage']['unclaimed'] or result['coverage']['anchor_errors']:
        sys.exit(1)


# ----------------------------------------------------------------------------------------------------------------
def positive_control():
    """Perturb one value in a scratch copy of the draft (s9.tex, Table S17 no-aging net saving without credit
    323.3 -> 323.4) and one in a scratch copy of main.tex (Table 5 'Net saving without terminal credit' 131.8 ->
    131.9); run the same audit on the copies in a subprocess; both must be reported as mismatches and nothing else
    may change."""
    tmp = tempfile.mkdtemp(prefix='wv8b_pc_')
    try:
        dd = os.path.join(tmp, 'draft')
        os.makedirs(dd)
        for part in ('s1', 's7', 's8', 's9'):
            shutil.copy(os.path.join(DRAFT, f'{part}.tex'), dd)
        s9 = os.path.join(dd, 's9.tex')
        t = open(s9).read()
        old = 'Net saving without terminal credit & 323.3 & 229.5 & 131.8'
        assert t.count(old) == 1
        open(s9, 'w').write(t.replace(old, 'Net saving without terminal credit & 323.4 & 229.5 & 131.8'))
        ms = subprocess.run(['git', '-C', CLONE, 'show', f'{MS_COMMIT}:main.tex'], capture_output=True,
                            text=True, check=True).stdout
        old_m = 'Net saving without terminal credit$^{\\text{a}}$} & 131.8     & 128.3'
        assert ms.count(old_m) == 1, ms.count(old_m)
        mp = os.path.join(tmp, 'main.tex')
        open(mp, 'w').write(ms.replace(old_m, 'Net saving without terminal credit$^{\\text{a}}$} & 131.9     & 128.3'))
        r = subprocess.run([sys.executable, os.path.abspath(__file__), '--inner', '--draft-dir', dd,
                            '--manuscript-tex', mp, '--no-positive-control'], capture_output=True, text=True)
        try:
            inner = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            return {'ok': False, 'stdout': r.stdout[-2000:], 'stderr': r.stderr[-4000:], 'returncode': r.returncode}
        nm = inner['non_match']
        caught_s9 = [i for i in nm if i['verdict'] == 'mismatch' and i['text_value'] == '323.4']
        caught_ms = [i for i in nm if i['verdict'] == 'mismatch' and i['text_value'] == '131.9']
        return {'scratch_dir_removed_after': True, 'perturbations': [
            {'file': 'draft s9.tex (scratch copy)', 'old': old, 'new': '323.4'},
            {'file': 'main.tex @0094530 (scratch copy)', 'old': old_m, 'new': '131.9'}],
            'inner_counts': inner['counts'], 'caught': caught_s9 + caught_ms, 'inner_non_match': nm,
            'stderr_tail': r.stderr[-1500:], 'returncode': r.returncode,
            'ok': bool(caught_s9) and bool(caught_ms)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ----------------------------------------------------------------------------------------------------------------
def run_audit(draft_dir, ms_path):
    ITEMS.clear()
    DESCRIPTORS.clear()
    DESCRIPTOR_MISSES.clear()
    ANCHOR_ERRORS.clear()
    # ---------------- texts
    if ms_path is None:
        ms_text = subprocess.run(['git', '-C', CLONE, 'show', f'{MS_COMMIT}:main.tex'], capture_output=True,
                                 text=True, check=True).stdout
        ms_label = f'git -C {CLONE} show {MS_COMMIT}:main.tex'
    else:
        ms_text = open(ms_path).read()
        ms_label = ms_path
    ms_sha = hashlib.sha256(ms_text.encode()).hexdigest()
    M = Doc('main.tex', ms_text, ms_label)
    M.add_region('abstract', '\\begin{abstract}', '\\end{abstract}')
    M.add_region('highlights', '\\begin{highlights}', '\\end{highlights}')
    M.add_region('sec4', '\\section{Results}', '\\section{Conclusions}')
    M.add_region('concl', '\\section{Conclusions}', '\\appendix')
    for rid, lab in (('tab4', 'tab:res_benchmark'), ('tab5', 'tab:res_selected_plan'), ('tab6', 'tab:res_ageing'),
                     ('tab7', 'tab:res_sensitivity_summary'), ('tabC1', 'tab:res_value_ladder'), ('tabC2', 'tab:res_stochastic'),
                     ('tabC3', 'tab:res_tv_conventions'), ('tabC4', 'tab:res_discount_rate'),
                     ('tabC5', 'tab:res_ageing_reference')):
        M.add_region(rid, '\\label{' + lab + '}', None, label_back_to='table')
    draft_texts = {}
    for p in ('s1', 's7', 's8', 's9'):
        draft_texts[p] = open(os.path.join(draft_dir, f'{p}.tex')).read()
    S9 = Doc('s9.tex', draft_texts['s9'], os.path.join(draft_dir, 's9.tex'))
    S9.add_region('s9', '\\section{', '\\end{table}\n', start_occ=0)
    S9.regions['s9'] = (0, len(S9.text))
    S7 = Doc('s7.tex', draft_texts['s7'], os.path.join(draft_dir, 's7.tex'))
    S7.regions['s7'] = (0, len(S7.text))
    S8 = Doc('s8.tex', draft_texts['s8'], os.path.join(draft_dir, 's8.tex'))
    S8.regions['s8'] = (0, len(S8.text))
    draft_sha = {p: hashlib.sha256(t.encode()).hexdigest() for p, t in draft_texts.items()}

    # ---------------- records
    rec = build_records()
    R = rec['R']

    def S(*names):
        out = []
        for n in names:
            s_ = R[n][1]
            out.extend(s_ if isinstance(s_, list) else [s_])
        return out

    def V(n):
        return R[n][0]

    audit_manuscript(M, R, V, S)
    audit_s9(S9, R, V, S)
    audit_s7(S7, R, V, S, rec)
    audit_s8(S8, R, V, S, rec)
    figs2 = audit_fig_s2(rec)
    carried = audit_carried(draft_dir)

    # ---------------- generic labels (price levels, discount-rate labels of table rows) -- listed, not values
    for doc, rids in ((M, ['abstract', 'highlights', 'sec4', 'concl', 'tabC1', 'tabC2', 'tabC3', 'tabC4', 'tabC5']),
                      (S9, ['s9'])):
        for rid in rids:
            label_pass(doc, rid)
    # ---------------- coverage
    coverage = {'unclaimed': [], 'descriptors': DESCRIPTORS, 'descriptor_anchor_misses': DESCRIPTOR_MISSES, 'anchor_errors': ANCHOR_ERRORS, 'regions': {}}
    scope_docs = [(M, ['abstract', 'highlights', 'sec4', 'concl', 'tabC1', 'tabC2', 'tabC3', 'tabC4', 'tabC5']),
                  (S9, ['s9'])]
    for doc, rids in scope_docs:
        for rid in rids:
            s, e = doc.regions[rid]
            toks = tokens2(doc.text, s, e)
            claimed = [(a, b) for a, b, _ in doc.claimed]
            n_struct = 0
            for t in toks:
                if any(a <= t['start'] and t['end'] <= b for a, b in claimed):
                    continue
                if structural(doc.text, t):
                    n_struct += 1
                    continue
                coverage['unclaimed'].append({'doc': doc.name, 'region': rid, 'line': doc.line_of(t['start']),
                                              'token': t['raw'],
                                              'context': doc.text[max(0, t['start'] - 60):t['end'] + 30]})
            coverage['regions'][f'{doc.name}:{rid}'] = {'numeric_tokens': len(toks), 'structural': n_struct}
    # S7 rows E67-E73 and S8 new rows: every numeric token of the audited cells is claimed by construction (cell-based)

    counts = {}
    for it in ITEMS:
        o = it['object']
        counts.setdefault(o, {}).setdefault(it['verdict'], 0)
        counts[o][it['verdict']] += 1
    counts['all'] = {}
    for it in ITEMS:
        counts['all'][it['verdict']] = counts['all'].get(it['verdict'], 0) + 1
    for ck in (figs2, carried):
        for c in ck['checks']:
            counts.setdefault(ck['object'], {}).setdefault(c['verdict'], 0)
            counts[ck['object']][c['verdict']] += 1
    return {'counts': counts, 'items': ITEMS, 'coverage': coverage, 'figure_s2_check': figs2,
            'carried_sample': carried, 'records_summary': rec['summary'],
            'texts': {'main.tex': {'source': ms_label, 'sha256': ms_sha},
                      **{f'{p}.tex': {'source': os.path.join(draft_dir, f'{p}.tex'), 'sha256': h}
                         for p, h in draft_sha.items()}},
            'rules': {'rounding': 'Decimal(repr(x)).quantize(10^-nd, ROUND_HALF_UP), nd = decimals written',
                      'boundary': f'|x*10^nd - floor - 0.5| < {BOUNDARY_TOL} (units of the last written digit)',
                      'R_eur': R_EUR, 'band_eur': BAND_EUR,
                      'class': 'not significant (indistinguishable) if |d| < R; not significant (unresolved) if '
                               '|d| <= R + 3 kEUR or V > R/4 or A_x + A_y > R/2 or a limit fails; else improvement '
                               '(d < 0) / worse (d > 0); same-plan settings: resolved if |d| >= R + 3 kEUR, V <= R/4, '
                               'limits met',
                      'V': 'V = nu_x + nu_y + |PR_x - PR_y| + G_x + G_y; nu recomputed here = max - min over the '
                           'last 10 cycles of per_cycle_record.jsonl of I + gross - TV (credit form) or I + gross '
                           '(no-credit form); PR, G, A read from the evaluation records'}}


LABEL_PATTERNS = (
    (r'(\d+(?:\.\d+)?) times the base prices', 'price-level label (paper level; record level = 2 x)'),
    (r'(\d+(?:\.\d+)?)\$\\times\$', 'price-level label (paper level; record level = 2 x)'),
    (r'\\quad\\textcolor\{blue\}\{(\d+)\\%\}', 'discount-rate row label'),
    (r'(?m)^\s*(\d+)\\% & ', 'discount-rate row label'),
    (r'(\d+(?:\.\d+)?)~MVA converter alternative', 'plan descriptor (1.25 MVA alternative; identity checked in C.1 row)'),
    (r'Cost of the (\d+(?:\.\d+)?)~MVA', 'plan descriptor (1.25 MVA alternative)'),
)


def label_pass(doc, rid):
    s, e = doc.regions[rid]
    claimed = [(a, b) for a, b, _ in doc.claimed]
    for pat, reason in LABEL_PATTERNS:
        for m in re.finditer(pat, doc.text[s:e]):
            a, b = s + m.start(1), s + m.end(1)
            if any(x <= a and b <= y for x, y in claimed):
                continue
            DESCRIPTORS.append({'doc': doc.name, 'region': rid, 'line': doc.line_of(a), 'token': doc.text[a:b],
                                'anchor': pat, 'reason': reason})
            doc.claimed.append((a, b, 'descriptor'))


def structural(text, t):
    s, e = t['start'], t['end']
    before = text[max(0, s - 40):s]
    after = text[e:e + 14]
    if re.search(r'(\\setlength\{\\tabcolsep\}\{|\\multicolumn\{|\\cmidrule\(lr\)\{|\\multicolumn\{\d+\}\{@\{\}l\}\{|'
                 r'\\setcounter\{(table|figure)\}\{)$', before):
        return True
    if re.search(r'\\boldsymbol\{$', before) or re.search(r'(tab|fig|sec|eq):[A-Za-z\-]*$', before):
        return True
    if re.match(r'(pt|cm|em|\\textwidth|\\linewidth|\}\{@)', after):
        return True
    if re.match(r'-\d', after) and re.search(r'\\cmidrule\(lr\)\{$', before):
        return True
    if re.search(r'\\cmidrule\(lr\)\{\d+-$', before):
        return True
    if re.search(r'\\multicolumn\{\d+\}\{c\}\{$', before) or re.search(r'\\multicolumn\{$', before):
        return True
    return False


# ----------------------------------------------------------------------------------------------------------------
# records: everything recomputed from primary files
# ----------------------------------------------------------------------------------------------------------------
def build_records():
    Rr = {}   # name -> (value, sources)
    summary = {}

    def put(n, v, s):
        Rr[n] = (v, s if isinstance(s, list) else [s])

    # ---- evaluations
    E = {k: ev(k) for k in EVD}
    for k, e in E.items():
        # identity checks of the record itself: F identity with the cost breakdown total (TV-in-objective evaluations)
        summary[k] = {'dir': e['dir'], 'I': e['I'], 'gross': e['gross'], 'TV': e['TV'], 'F': e['F'],
                      'tv_in_objective': e['tv_in_objective'], 'nu': e['nu'], 'nu_noTV': e['nu_noTV'],
                      'flex_mult': e['flex_mult'], 'flex_mult_cb': e['flex_mult_cb'], 'cycles_run': e['cycles_run'],
                      'last_cycle': e['last_cycle'], 'child_h': (e['child_s'] or 0) / 3600,
                      'total_cb_minus_I_plus_gross_minus_TV': e['total_cb'] - e['F_with_tv_formula']}

    # ---- numerical terms (PR, A, G, k*, gates) from the evaluation-level records named by the planner
    pce_p = f'{P56}/degr_ladder_n5_2x_eval_v1/degr_ladder_n5_eval.json'
    pce = J(pce_p)
    t5_p = f'{P56}/t5fill_v1_eval/t5fill_eval.json'
    t5 = J(t5_p)
    terms_map = {'n5_1x': ('pc', 'baseline'), 'x0_1x': ('pc', 'x0'), 'n5_notv_1x': ('pc', 'notv'),
                 'pcA': ('pc', 'n5_no_ageing'), 'pcB': ('pc', 'n5_cycling_only'), 'pcC': ('pc', 'n5_cycling_only_notv'),
                 'n9_1x': ('t5', ('B', 'n9_y2030_p1_e4')), 'n5_05': ('t5', ('A', 'n5_y2030_p1_e4')),
                 'n5p125_05': ('t5', ('A', 'n5_y2030_p1.25_e4')), 'n9_05': ('t5', ('A', 'n9_y2030_p1_e4')),
                 'x0_05': ('t5c', 'x0_1.0'), 'n5p125_1x': ('t5c', 'n5_p1.25_2.0')}
    for k, (kind, key) in terms_map.items():
        e = E[k]
        if kind == 'pc':
            row = pce['rows'][key]
            e.update(PR=row['V']['PR'], G=row['V']['G'], A=row['V']['A'], S_rec=row['V']['S'],
                     S_noTV_rec=row.get('S_noTV'), kstar=row['convergence']['k_star'],
                     gates=row['gates'], terms_src=src(pce_p, f'/rows/{key}/V; /rows/{key}/convergence/k_star; '
                                                             f'/rows/{key}/gates'),
                     eval_key=row['identity']['eval_key'])
        elif kind == 't5':
            root, plan = key
            p = t5['roots'][root]['plans'][plan]
            e.update(PR=p['terms']['Pi_PR'], G=p['terms']['G'], A=p['terms']['A'], S_rec=p['terms']['nu_S_10cycle_range'],
                     kstar=p['convergence']['k_star'], gates=p['limits']['gates'],
                     terms_src=src(t5_p, f'/roots/{root}/plans/{plan}/terms; ../convergence/k_star; ../limits/gates'))
        else:
            c = t5['comparators'][key]
            e.update(PR=c['summary']['V']['PR'], G=c['summary']['V']['G'], A=c['summary']['V']['A'],
                     S_rec=c['summary']['V']['S'], kstar=c['convergence']['k_star'],
                     gates=c['summary'].get('gates') or c.get('limits', {}).get('gates'),
                     terms_src=src(t5_p, f'/comparators/{key}/summary/V; ../convergence/k_star'))
        e['gates_ok'] = bool(e.get('gates')) and all(e['gates'].values())

    # consistency: nu recomputed here from per_cycle_record.jsonl against the S recorded in the evaluation-level record
    summary['nu_recomputed_vs_record_S'] = {k: {'nu': E[k]['nu'], 'nu_noTV': E[k]['nu_noTV'], 'S_record': E[k].get('S_rec'),
                                                'S_noTV_record': E[k].get('S_noTV_rec'),
                                                'abs_diff': abs(E[k]['nu'] - E[k]['S_rec'])}
                                            for k in terms_map}
    # V of the no-credit quantities in the two forms (S8 D36 / D37 print the credit form; S18 rows 4-5 the no-credit form)
    summary['V_forms_no_credit_quantities'] = {
        'D36 pcC vs x0': {'credit_form': vpair(E['pcC'], E['x0_1x'], False), 'no_credit_form': vpair(E['pcC'], E['x0_1x'], True)},
        'D37 pcA vs x0': {'credit_form': vpair(E['pcA'], E['x0_1x'], False), 'no_credit_form': vpair(E['pcA'], E['x0_1x'], True)},
        'S18 r4 pcA vs pcC': {'credit_form': vpair(E['pcA'], E['pcC'], False), 'no_credit_form': vpair(E['pcA'], E['pcC'], True)},
        'S18 r5 pcC vs notv': {'credit_form': vpair(E['pcC'], E['n5_notv_1x'], False),
                               'no_credit_form': vpair(E['pcC'], E['n5_notv_1x'], True)}}

    def cb(k):
        return [E[k]['cb_src']]

    def cl(k):
        return [E[k]['cl_src']]

    x0 = E['x0_1x']
    F0 = x0['F']
    put('F0_1x', F0, cb('x0_1x'))
    # ---- selected plan and alternatives at 1x
    for k, nm in (('n5_1x', 'n5'), ('n5p125_1x', 'n5p125'), ('n9_1x', 'n9'), ('n7_1x', 'n7')):
        e = E[k]
        put(f'I_{nm}', e['I'], cb(k))
        put(f'TV_{nm}', e['TV'], cb(k))
        put(f'opsave_{nm}', x0['gross'] - e['gross'], cb('x0_1x') + cb(k))
        put(f'ns_{nm}', F0 - e['F'], cb('x0_1x') + cb(k))
    for k, nm in (('n5_notv_1x', 'n5'), ('n5p125_notv_1x', 'n5p125')):
        e = E[k]
        put(f'nsnc_{nm}', F0 - (e['I'] + e['gross']), cb('x0_1x') + cb(k))
    n5, n5n = E['n5_1x'], E['n5_notv_1x']
    # components (paper's B3 definition: avoided = x0 minus plan, DSO blocks flexibility_cost_internal, TSO generation)
    put('dn_n5', comp_sum(x0, 'DSO', 'flex') - comp_sum(n5, 'DSO', 'flex'), cl('x0_1x') + cl('n5_1x'))
    put('tn_n5', comp_sum(x0, 'TSO', 'gen') - comp_sum(n5, 'TSO', 'gen'), cl('x0_1x') + cl('n5_1x'))
    put('dnshare_opsave', V_(Rr, 'dn_n5') / V_(Rr, 'opsave_n5'), Rr['dn_n5'][1] + Rr['opsave_n5'][1])
    put('ns_over_I', V_(Rr, 'ns_n5') / V_(Rr, 'I_n5'), Rr['ns_n5'][1])
    for yr, per in (('2025', '2025-2029'), ('2030', '2030-2034'), ('2035', '2035-2039')):
        put(f'dn_n5_{yr}', comp_sum(x0, 'DSO', 'flex', year=yr) - comp_sum(n5, 'DSO', 'flex', year=yr),
            cl('x0_1x') + cl('n5_1x'))
        put(f'tn_n5_{yr}', comp_sum(x0, 'TSO', 'gen', year=yr) - comp_sum(n5, 'TSO', 'gen', year=yr),
            cl('x0_1x') + cl('n5_1x'))
        for nd_ in ('5', '7', '9'):
            put(f'dn_n5_{yr}_node{nd_}', comp_sum(x0, 'DSO', 'flex', node=nd_, year=yr)
                - comp_sum(n5, 'DSO', 'flex', node=nd_, year=yr), cl('x0_1x') + cl('n5_1x'))
        for day in ('Spring', 'Summer', 'Autumn', 'Winter'):
            put(f'dn_n5_{yr}_{day}', comp_sum(x0, 'DSO', 'flex', year=yr, day=day)
                - comp_sum(n5, 'DSO', 'flex', year=yr, day=day), cl('x0_1x') + cl('n5_1x'))
            put(f'tn_n5_{yr}_{day}', comp_sum(x0, 'TSO', 'gen', year=yr, day=day)
                - comp_sum(n5, 'TSO', 'gen', year=yr, day=day), cl('x0_1x') + cl('n5_1x'))
    for day in ('Spring', 'Summer', 'Autumn', 'Winter'):
        put(f'dn_n5_H_{day}', comp_sum(x0, 'DSO', 'flex', day=day) - comp_sum(n5, 'DSO', 'flex', day=day),
            cl('x0_1x') + cl('n5_1x'))
        put(f'tn_n5_H_{day}', comp_sum(x0, 'TSO', 'gen', day=day) - comp_sum(n5, 'TSO', 'gen', day=day),
            cl('x0_1x') + cl('n5_1x'))
    for nd_ in ('5', '7', '9'):
        put(f'dn_n5_H_node{nd_}', comp_sum(x0, 'DSO', 'flex', node=nd_) - comp_sum(n5, 'DSO', 'flex', node=nd_),
            cl('x0_1x') + cl('n5_1x'))
    put('share_node5', V_(Rr, 'dn_n5_H_node5') / V_(Rr, 'dn_n5'), Rr['dn_n5'][1])
    put('share_node79', 1 - V_(Rr, 'dn_n5_H_node5') / V_(Rr, 'dn_n5'), Rr['dn_n5'][1])
    # per period unit utilisation (selected plan, each aging setting)
    for k, nm in (('n5_1x', 'base'), ('pcA', 'A'), ('pcB', 'B')):
        p5 = E[k]['pct']['5']
        for yr in ('2030', '2035'):
            c = p5[f'2030|{yr}']
            kp = f'/per_cohort_throughput/5/2030|{yr}'
            put(f'efc_{nm}_{yr}', c['efc_per_day'], [dict(E[k]['cb_src'], key=kp + '/efc_per_day')])
            put(f'soh_{nm}_{yr}', c['soh_cumul'], [dict(E[k]['cb_src'], key=kp + '/soh_cumul')])
            put(f'eav_{nm}_{yr}', c['e_available_mwh'], [dict(E[k]['cb_src'], key=kp + '/e_available_mwh')])
    # ---- Part C
    for k, nm in (('pcA', 'A'), ('pcB', 'B'), ('pcC', 'C')):
        e = E[k]
        put(f'opsave_{nm}', x0['gross'] - e['gross'], cb('x0_1x') + cb(k))
        put(f'dn_{nm}', comp_sum(x0, 'DSO', 'flex') - comp_sum(e, 'DSO', 'flex'), cl('x0_1x') + cl(k))
        put(f'tn_{nm}', comp_sum(x0, 'TSO', 'gen') - comp_sum(e, 'TSO', 'gen'), cl('x0_1x') + cl(k))
        put(f'TV_{nm}', e['TV'], cb(k))
        put(f'nswc_{nm}', F0 - (e['I'] + e['gross'] - e['TV']), cb('x0_1x') + cb(k))
        put(f'nsnc_{nm}', F0 - (e['I'] + e['gross']), cb('x0_1x') + cb(k))
    put('opsave_base', V_(Rr, 'opsave_n5'), Rr['opsave_n5'][1])
    op = {k: V_(Rr, f'opsave_{k}') for k in ('A', 'B', 'base')}
    put('pc_red_total', (op['A'] - op['base']) / op['A'], Rr['opsave_A'][1] + Rr['opsave_n5'][1])
    put('pc_red_cyc', (op['A'] - op['B']) / op['A'], Rr['opsave_A'][1] + Rr['opsave_B'][1])
    put('pc_red_cal', (op['B'] - op['base']) / op['A'], Rr['opsave_B'][1] + Rr['opsave_n5'][1])
    put('pc_BC_opdiff', abs(V_(Rr, 'opsave_B') - V_(Rr, 'opsave_C')), Rr['opsave_B'][1] + Rr['opsave_C'][1])
    put('pc_base_notv_opdiff', abs(n5['gross'] - n5n['gross']), cb('n5_1x') + cb('n5_notv_1x'))
    # V of pairs (credit form and no-credit form)
    for a, b, nm, nc in (('pcA', 'x0_1x', 'V_A_x0', False), ('pcB', 'x0_1x', 'V_B_x0', False),
                         ('n5_1x', 'x0_1x', 'V_base_x0', False), ('pcC', 'x0_1x', 'V_C_x0', False),
                         ('pcA', 'pcB', 'V_A_B', False), ('pcB', 'n5_1x', 'V_B_base', False),
                         ('pcA', 'n5_1x', 'V_A_base', False), ('pcA', 'pcC', 'V_A_C_nc', True),
                         ('pcC', 'n5_notv_1x', 'V_C_notv_nc', True), ('pcB', 'pcC', 'V_B_C', False),
                         ('pcA', 'pcC', 'V_A_C', False), ('pcC', 'n5_notv_1x', 'V_C_notv', False),
                         ('n5_notv_1x', 'x0_1x', 'V_notv_x0', False),
                         ('n9_1x', 'n5_1x', 'V_n9_n5', False), ('n9_1x', 'x0_1x', 'V_n9_x0', False),
                         ('n5_05', 'x0_05', 'V_n5_x0_05', False), ('n5p125_05', 'x0_05', 'V_n5p125_x0_05', False),
                         ('n9_05', 'x0_05', 'V_n9_x0_05', False)):
        ea, eb = E[a], E[b]
        put(nm, vpair(ea, eb, nc), [ea['pc_src'], eb['pc_src'], ea['terms_src'], eb['terms_src']])
    # ---- 0.5x, 0.75x, 1.5x ladders (F from cost breakdowns)
    for lvl in ('05', '075', '15'):
        for p in ('n7', 'n5', 'n5p125', 'n9'):
            put(f'ns_{p}_{lvl}', E[f'x0_{lvl}']['F'] - E[f'{p}_{lvl}']['F'], cb(f'x0_{lvl}') + cb(f'{p}_{lvl}'))
        put(f'F0_{lvl}', E[f'x0_{lvl}']['F'], cb(f'x0_{lvl}'))
    for p in ('n7', 'n5p125', 'n9'):
        Rr[f'ns_{p}_1x_'] = Rr[f'ns_{p}']
    for nb in ('nb_n5_025_05_05', 'nb_n5_025_1_05', 'nb_n7_025_05_05', 'nb_n9_025_05_05', 'nb_n9_025_1_05'):
        put(f'inc_{nb}', E[nb]['F'] - E['x0_05']['F'], cb('x0_05') + cb(nb))
    incs = [V_(Rr, f'inc_{nb}') for nb in ('nb_n5_025_05_05', 'nb_n5_025_1_05', 'nb_n7_025_05_05',
                                           'nb_n9_025_05_05', 'nb_n9_025_1_05')]
    put('nb_min', min(incs), [s for nb in ('nb_n5_025_05_05', 'nb_n5_025_1_05', 'nb_n7_025_05_05', 'nb_n9_025_05_05',
                                            'nb_n9_025_1_05') for s in Rr[f'inc_{nb}'][1]])
    put('nb_max', max(incs), Rr['nb_min'][1])
    # ---- pairs at 1x
    put('pair_125_n5', E['n5p125_1x']['F'] - n5['F'], cb('n5p125_1x') + cb('n5_1x'))
    put('pair_n9_n5', E['n9_1x']['F'] - n5['F'], cb('n9_1x') + cb('n5_1x'))
    put('pair_125_n5_notv', (E['n5p125_notv_1x']['I'] + E['n5p125_notv_1x']['gross']) - (n5n['I'] + n5n['gross']),
        cb('n5p125_notv_1x') + cb('n5_notv_1x'))
    put('pair_n7_n5', E['n7_1x']['F'] - n5['F'], cb('n7_1x') + cb('n5_1x'))
    put('ratio_15_over_1', V_(Rr, 'ns_n5_15') / V_(Rr, 'ns_n5'), Rr['ns_n5_15'][1] + Rr['ns_n5'][1])
    # ---- scenario set
    spx, sp5, sp7 = E['sp_x0'], E['sp_n5'], E['sp_n7']
    put('sp_ns_n5', spx['F'] - sp5['F'], cb('sp_x0') + cb('sp_n5'))
    put('sp_ns_n7', spx['F'] - sp7['F'], cb('sp_x0') + cb('sp_n7'))
    put('sp_pair_n7_n5', sp7['F'] - sp5['F'], cb('sp_x0') + cb('sp_n7'))
    put('sp_dn', comp_sum(spx, 'DSO', 'flex') - comp_sum(sp5, 'DSO', 'flex'), cl('sp_x0') + cl('sp_n5'))
    put('sp_tn', comp_sum(spx, 'TSO', 'gen') - comp_sum(sp5, 'TSO', 'gen'), cl('sp_x0') + cl('sp_n5'))
    put('sp_pen', comp_sum(spx, 'TSO', 'det') + comp_sum(spx, 'DSO', 'det') - comp_sum(sp5, 'TSO', 'det')
        - comp_sum(sp5, 'DSO', 'det'), cl('sp_x0') + cl('sp_n5'))
    put('sp_TV', sp5['TV'], cb('sp_n5'))
    put('sp_I', sp5['I'], cb('sp_n5'))
    put('sp_rel_lower', 1 - V_(Rr, 'sp_ns_n5') / V_(Rr, 'ns_n5'), Rr['sp_ns_n5'][1] + Rr['ns_n5'][1])
    put('sp_child_h_min', min(e['child_s'] for e in (spx, sp5, sp7)) / 3600, [e['er_src'] for e in (spx, sp5, sp7)])
    put('sp_child_h_max', max(e['child_s'] for e in (spx, sp5, sp7)) / 3600, [e['er_src'] for e in (spx, sp5, sp7)])
    rss = []
    for e in (spx, sp5, sp7):
        w = J(f"{e['dir']}/wait4_rusage.json")
        rss.append((w.get('ru_maxrss_bytes') or w.get('ru_maxrss')) if isinstance(w, dict) else None)
    er_rss = [J(f"{e['dir']}/evaluation_record.json")['peak_rss']['child_python_process_ru_maxrss'] for e in (spx, sp5, sp7)]
    put('sp_rss_gb_mean', sum(er_rss) / 3 / 1e9, [dict(e['er_src'], key='/peak_rss/child_python_process_ru_maxrss')
                                                   for e in (spx, sp5, sp7)])
    summary['sp_rss_bytes_evaluation_record'] = er_rss
    summary['sp_rss_wait4'] = rss
    # ---- reference unit aging (Table C.5)
    for k, nm in (('n7_1x', 'cc'), ('n7_cyc_1x', 'cyc'), ('n7_noage_1x', 'none')):
        e = E[k]
        put(f'ru_value_{nm}', x0['gross'] - e['gross'], cb('x0_1x') + cb(k))
        put(f'ru_ns_{nm}', F0 - e['F'], cb('x0_1x') + cb(k))
        sohs = [c['soh_cumul'] for c in e['pct']['7'].values()]
        put(f'ru_minsoh_{nm}', min(sohs), [dict(e['cb_src'], key='/per_cohort_throughput/7/*/soh_cumul (min)')])
    put('ru_I', E['n7_1x']['I'], cb('n7_1x'))
    # horizon averages weighted by the discount factors of the representative years (Table C.5 footnote):
    # w_y = (1 + r)^-(y - 2025), r and years from SRP1.json; rated energy 1 MWh from the plan label e1
    srp_ = J('data/SRP1/SRP1.json')
    r_ = srp_['DiscountFactor']
    yrs_ = sorted(srp_['Years'])
    w_ = {y: (1 + r_) ** -(int(y) - int(yrs_[0])) for y in yrs_}
    for k, nm in (('n7_1x', 'cc'), ('n7_cyc_1x', 'cyc'), ('n7_noage_1x', 'none')):
        e = E[k]
        c7 = e['pct']['7']
        efc = sum(w_[y] * c7[f'2025|{y}']['efc_per_day'] for y in yrs_) / sum(w_.values())
        ae = sum(w_[y] * c7[f'2025|{y}']['e_available_mwh'] / 1.0 for y in yrs_) / sum(w_.values())
        ks = [dict(e['cb_src'], key='/per_cohort_throughput/7/2025|{2025,2030,2035}/{efc_per_day,e_available_mwh}'),
              src('data/SRP1/SRP1.json', '/DiscountFactor, /Years')]
        put(f'ru_efc_{nm}', efc, ks)
        put(f'ru_ae_{nm}', ae, ks)
    summary['pv_weights_used'] = w_
    vru = {k: V_(Rr, f'ru_value_{k}') for k in ('cc', 'cyc', 'none')}
    put('ru_red_total', (vru['none'] - vru['cc']) / vru['none'], Rr['ru_value_cc'][1] + Rr['ru_value_none'][1])
    put('ru_red_cyc', (vru['none'] - vru['cyc']) / vru['none'], Rr['ru_value_cyc'][1] + Rr['ru_value_none'][1])
    put('ru_red_cal', (vru['cyc'] - vru['cc']) / vru['none'], Rr['ru_value_cyc'][1] + Rr['ru_value_cc'][1])
    # ---- terminal-credit conventions (frozen derived records, read at their source keys)
    tv1_p = f'{P56}/tv_repricing_v1/tv_repricing.json'
    tv2_p = f'{P56}/tv_repricing_v2/tv_repricing_v2.json'
    nt_p = f'{P56}/phase2x_notv_v1_eval/fixed_plan_eval.json'
    tv1, tv2, nt = J(tv1_p), J(tv2_p), J(nt_p)
    row47 = tv1['per_evaluation_table'][47]
    assert row47.get('label', row47.get('candidate', 'n5_y2030_p1_e4')) is not None
    fx = row47['dF_vs_x0']
    put('tv_iv_exact', -fx['iv_product_plus_converter'], src(tv1_p, '/per_evaluation_table[47]/dF_vs_x0/iv_product_plus_converter'))
    put('tv_ii_lo', ptr(tv2, '/phases/2x/comparisons/ii_min[65]/lo'), src(tv2_p, '/phases/2x/comparisons/ii_min[65]/lo'))
    put('tv_ii_hi', ptr(tv2, '/phases/2x/comparisons/ii_min[65]/hi'), src(tv2_p, '/phases/2x/comparisons/ii_min[65]/hi'))
    # (iii), (v) re-optimised = no-credit re-optimised net saving + (fixed-dispatch credit difference c - no credit)
    nc = V_(Rr, 'nsnc_n5')
    put('tv_iii_reopt', nc + (-fx['iii_remaining_life'] - (-fx['no_tv'])),
        Rr['nsnc_n5'][1] + [src(tv1_p, '/per_evaluation_table[47]/dF_vs_x0/{iii_remaining_life,no_tv}')])
    put('tv_v_reopt', nc + (-fx['v_remaining_life_plus_converter'] - (-fx['no_tv'])),
        Rr['nsnc_n5'][1] + [src(tv1_p, '/per_evaluation_table[47]/dF_vs_x0/{v_remaining_life_plus_converter,no_tv}')])
    put('tvpair_iv', ptr(tv2, '/phases/2x/comparisons/iv_product_plus_converter[57]/dF'),
        src(tv2_p, '/phases/2x/comparisons/iv_product_plus_converter[57]/dF'))
    put('tvpair_v', ptr(nt, '/verdicts/R-conv/dF_reopt_vs_reference/n5_y2030_p1.25_e4/v_remaining_life_plus_converter'),
        src(nt_p, '/verdicts/R-conv/dF_reopt_vs_reference/n5_y2030_p1.25_e4/v_remaining_life_plus_converter'))
    put('tvpair_iii', V_(Rr, 'pair_125_n5_notv'), Rr['pair_125_n5_notv'][1])
    # check of the tv_repricing row identity
    summary['tv_repricing_v1_row47_keys'] = {k: row47[k] for k in row47 if isinstance(row47[k], str)}
    alts = [V_(Rr, 'tv_ii_lo'), V_(Rr, 'tv_ii_hi'), V_(Rr, 'tv_iii_reopt'), V_(Rr, 'tv_iv_exact'), V_(Rr, 'tv_v_reopt')]
    put('tv_alt_min', min(alts), Rr['tv_iv_exact'][1])
    put('tv_alt_max', max(alts), Rr['tv_v_reopt'][1])
    # ---- discount rate (operation fixed at 2 %)
    dr_p = f'{P56}/discount_repricing_v1/discount_repricing.json'
    dr = J(dr_p)
    for i, t in enumerate(dr['result']['table']):
        rate = int(round(t['rate'] * 100))
        pl = t['plans']
        pk = {kk: kk for kk in pl}
        n5k = [kk for kk in pl if kk.startswith('n5')][0]
        unk = [kk for kk in pl if kk not in ('x0', n5k)][0]
        put(f'dr_n5_{rate}', pl['x0']['F'] - pl[n5k]['F'], src(dr_p, f'/result/table[{i}]/plans/{{x0,{n5k}}}/F'))
        put(f'dr_ru_{rate}', pl['x0']['F'] - pl[unk]['F'], src(dr_p, f'/result/table[{i}]/plans/{{x0,{unk}}}/F'))
        put(f'dr_I_n5_{rate}', pl[n5k]['I'], src(dr_p, f'/result/table[{i}]/plans/{n5k}/I'))
    put('dr_be_ru', ptr(dr, '/result/break_even/unit_minus_x0/roots_fixed_operation')[0],
        src(dr_p, '/result/break_even/unit_minus_x0/roots_fixed_operation'))
    # ---- budget, ratio, installation-year cost
    esp_p = 'data/SRP1/SharedESS/SRP1_ESS_Params.json'
    esp = J(esp_p)
    put('budget', esp['budget'], src(esp_p, '/budget'))
    put('max_e2p', esp['max_energy_to_power_factor'], src(esp_p, '/max_energy_to_power_factor'))
    put('min_soh', esp['ageing']['minimum_soh'], src(esp_p, '/ageing/minimum_soh'))
    fpt_p = f'{P56}/fixed_plan_tests_v2/fixed_plan_tests.json'
    put('I_n5_2025', ptr(J(fpt_p), '/checks[15]/detail/n5_y2025_p1_e4'), src(fpt_p, '/checks[15]/detail/n5_y2025_p1_e4'))
    # ---- benchmark
    b3_p = 'data/SRP1/Results/P515S53/w116_benchmark_nrf/report_v3/report_v3.json'
    b130_p = 'data/SRP1/Results/P515S53/w130_benchmark_addendum/w130_benchmark_addendum.json'
    b89_p = 'data/SRP1/Results/P515S55/a89_w184_w185_claims/a89_w184_w185_claims.json'
    b3, b130, b89 = J(b3_p), J(b130_p), J(b89_p)
    qc, qpt, qpa = (ptr(b3, '/coordinated/q'), ptr(b3, '/per_arm_nrf/price_taker/q_best'),
                    ptr(b3, '/per_arm_nrf/passive/q_best'))
    put('b_qc', qc, src(b3_p, '/coordinated/q'))
    put('b_qpt', qpt, src(b3_p, '/per_arm_nrf/price_taker/q_best'))
    put('b_qpa', qpa, src(b3_p, '/per_arm_nrf/passive/q_best'))
    put('b_dpt', qpt - qc, src(b3_p, '/per_arm_nrf/price_taker/q_best - /coordinated/q'))
    put('b_dpa', qpa - qc, src(b3_p, '/per_arm_nrf/passive/q_best - /coordinated/q'))
    put('b_pct', (qpt - qc) / qpt, src(b3_p, '(q_best(price_taker) - q(coordinated)) / q_best(price_taker)'))
    nst = {arm: len(ptr(b3, f'/per_arm_nrf/{arm}/q_by_start')) for arm in ('price_taker', 'passive')}
    put('b_nstarts', nst, src(b3_p, '/per_arm_nrf/{price_taker,passive}/q_by_start (count)'))
    cbase = '/curtailment_table/arms_and_variants_phase_A/'
    k_pt = cbase + 'nrf_arm_price_taker_warm_from_certified_r2/signed_parts/positive_part/mwh_day_weighted'
    k_pa = cbase + 'nrf_arm_passive_perturbed_r2/signed_parts/positive_part/mwh_day_weighted'
    k_c = '/curtailment_table/coordinated/settled_cycle_181_signed_parts_from_models/positive_part/mwh_day_weighted'
    put('b_curt_pt', ptr(b3, k_pt), src(b3_p, k_pt))
    put('b_curt_pa', ptr(b3, k_pa), src(b3_p, k_pa))
    put('b_curt_c', ptr(b3, k_c), src(b3_p, k_c))
    # which start is the lowest-cost one for each arm (to check that the curtailment row is that start)
    summary['benchmark_best_start'] = {arm: ptr(b3, f'/per_arm_nrf/{arm}/best_start') for arm in ('price_taker', 'passive')}
    tso = ptr(b130, '/task1/totals/benefit_price_taker/TSO')
    dso = ptr(b130, '/task1/totals/benefit_price_taker/DSO')
    put('b_tso_share', tso / (tso + dso), src(b130_p, '/task1/totals/benefit_price_taker/{TSO,DSO}'))
    put('b_dso_share', dso / (tso + dso), src(b130_p, '/task1/totals/benefit_price_taker/{TSO,DSO}'))
    summary['benchmark_split_sum_minus_dpt'] = tso + dso - (qpt - qc)
    put('b_nonneg', ptr(b89, '/part1_w184_section_4_4/differences_eur/Q_C_NRF_minus_Q_C_OPEN'),
        src(b89_p, '/part1_w184_section_4_4/differences_eur/Q_C_NRF_minus_Q_C_OPEN'))
    # ---- coordination vs centralized
    cal_p = f'{P56}/step4_calib_v2/calib_evaluation_20261130T082247.json'
    cal = J(cal_p)
    for nm, inst, blk in (('A', 'A', '2025|Winter'), ('B', 'B', '2035|Summer')):
        b = cal['instances'][inst]['blocks'][blk]
        put(f'cal_rel_{nm}', b['decision']['terminal']['e_b'] / b['w_b_C_central_eur'],
            src(cal_p, f'/instances/{inst}/blocks/{blk}/decision/terminal/e_b / w_b_C_central_eur'))
    # ---- accounting
    acc_p = f'{P56}/ms_accounting_v2/ms_accounting_v2.json'
    acc = J(acc_p)
    fam = acc['blocks']['a']['families']
    n_runs = 0
    n_evals = 0
    wall = 0.0
    fam_stats = {}
    settled_ev_child_h = []
    plans_by_level = {'1x': set(), '0.5x': set()}
    hours_by_level = {'1x': 0.0, '0.5x': 0.0}
    max_conc = 0
    for fname, fv in fam.items():
        fw, fe = 0.0, 0
        for L in fv['launches']:
            lp = L['launch_record']
            lr = J(lp)
            fw += lr['wall_s']
            n_runs += 1
            if 'records' in lr:
                recs = lr['records']
                base = os.path.dirname(os.path.dirname(lp)) if '/launches/' in lp else os.path.dirname(lp)
                dirs = [os.path.join(base, r_['eval_dir']) for r_ in recs]
            else:   # SP launcher
                cid = lr['campaign_id']
                root = os.path.dirname(lp)
                cdir = [x for x in os.listdir(root) if x.startswith('campaign_') and x.endswith(cid.replace('s56sp2x_v2_', ''))]
                dirs = [os.path.join(root, cdir[0], 'evals', x) for x in os.listdir(os.path.join(root, cdir[0], 'evals'))]
            fe += len(dirs)
            max_conc = max(max_conc, len(dirs)) if fname != 'sp_2x' else max_conc
            for dd in dirs:
                er = J(os.path.join(dd, 'evaluation_record.json'))
                cyc = er.get('cycles_run')
                ch = (er.get('wall_time_s') or {}).get('child_process_s')
                if fname != 'sp_2x' and cyc == 300:
                    settled_ev_child_h.append(ch / 3600)
                lvl = {'ev2x_pilot': '1x', 'ev2x_phase_v2': '1x', 'ev2x_phase_v3': '1x', 'ev1x_phase': '0.5x',
                       'ev1x_confirm': '0.5x'}.get(fname)
                if lvl:
                    cc = er['candidate_canonical']['nodes']
                    key = tuple(sorted((n_, y_, tuple(v_)) for n_, ys in cc.items() for y_, v_ in ys.items()
                                       if any(x_ != 0 for x_ in v_)))
                    plans_by_level[lvl].add(key)
        n_evals += fe
        wall += fw
        fam_stats[fname] = {'launches': len(fv['launches']), 'evaluations': fe, 'wall_h': fw / 3600}
        lvl = {'ev2x_pilot': '1x', 'ev2x_phase_v2': '1x', 'ev2x_phase_v3': '1x', 'ev1x_phase': '0.5x',
               'ev1x_confirm': '0.5x'}.get(fname)
        if lvl:
            hours_by_level[lvl] += fw / 3600
    summary['accounting_recomputed'] = {'families': fam_stats, 'runs': n_runs, 'evaluations': n_evals,
                                        'wall_h': wall / 3600, 'n_settled_ev': len(settled_ev_child_h),
                                        'max_evaluations_per_launch_ev': max_conc}
    asrc = [src(acc_p, '/blocks/a/families/*/launches/*/launch_record (launch records and their evaluation records '
                       'read here)')]
    put('acc_runs', n_runs, asrc)
    put('acc_evals', n_evals, asrc)
    put('acc_h', wall / 3600, asrc)
    put('acc_runs_v2', acc['blocks']['a']['totals']['n_launches'], src(acc_p, '/blocks/a/totals/n_launches'))
    put('acc_evals_v2', acc['blocks']['a']['totals']['n_evaluations_run'], src(acc_p, '/blocks/a/totals/n_evaluations_run'))
    put('acc_h_v2', acc['blocks']['a']['totals']['launch_wall_h_sum'], src(acc_p, '/blocks/a/totals/launch_wall_h_sum'))
    ct = acc['blocks']['c']['totals']
    put('acc_c_evals', ct['n_evaluations_run'], src(acc_p, '/blocks/c/totals/n_evaluations_run'))
    put('acc_c_h', ct['launch_wall_h_sum'], src(acc_p, '/blocks/c/totals/launch_wall_h_sum'))
    put('acc_1x_plans', len(plans_by_level['1x']), asrc)
    put('acc_1x_h', hours_by_level['1x'], asrc)
    put('acc_05_plans', len(plans_by_level['0.5x']), asrc)
    put('acc_05_h', hours_by_level['0.5x'], asrc)
    put('ev_child_h_min', min(settled_ev_child_h), asrc)
    put('ev_child_h_max', max(settled_ev_child_h), asrc)
    put('ev_max_parallel', max_conc, asrc)
    # Part C wall (eval json T and the queue log bracket)
    T_ = pce['predictions_scored']['T']
    put('pc_wall_h', T_['launch_wall_h'], src(pce_p, '/predictions_scored/T/launch_wall_h'))
    ql_p = f'{P56}/s56_overnight_queue_logs/partc_queue_20261212T111644Z_2720.log'
    ql = T(ql_p)
    st = re.search(r'^(\S+) step 1 \S+: launch 001 start', ql, re.M).group(1)
    ex = re.search(r'^(\S+) step 1 \S+: launch 001 exit 0', ql, re.M).group(1)
    f_ = '%Y-%m-%dT%H:%M:%SZ'
    br = (datetime.strptime(ex, f_) - datetime.strptime(st, f_)).total_seconds() / 3600
    put('pc_queue_h', br, src(ql_p, 'launch 001 exit - launch 001 start'))
    put('pc_n_evals', len([r for r in ('n5_no_ageing', 'n5_cycling_only', 'n5_cycling_only_notv') if r in pce['rows']]),
        src(pce_p, '/rows/{n5_no_ageing,n5_cycling_only,n5_cycling_only_notv}'))
    # hardware
    a1_p = f'{P56}/ms_accounting_v1/ms_accounting.json'
    hw = J(a1_p)['hardware']['sysctl_now']
    put('hw_ncpu', int(hw['hw.ncpu']), src(a1_p, '/hardware/sysctl_now/hw.ncpu'))
    put('hw_mem_gib', int(hw['hw.memsize']) / 2 ** 30, src(a1_p, '/hardware/sysctl_now/hw.memsize (/2^30)'))
    put('hw_cpu', hw['machdep.cpu.brand_string'], src(a1_p, '/hardware/sysctl_now/machdep.cpu.brand_string'))
    put('hw_model', [ln for ln in J(a1_p)['hardware']['system_profiler_hardware_now'] if 'Model Name' in ln],
        src(a1_p, '/hardware/system_profiler_hardware_now'))
    # search termination (both searches retained the initial incumbent after a complete poll)
    terms = {}
    for ph, path in (('1x', f'{P56}/phase2x_ev_v3/phase_results.json'), ('0.5x', f'{P56}/phase1x_ev_v1/phase_results.json')):
        pr = J(path)
        s_ = json.dumps(pr)
        terms[ph] = {'complete_poll_no_accepted_candidate': 'complete_poll_no_accepted_candidate' in s_}
    put('search_terms', terms, [src(f'{P56}/phase2x_ev_v3/phase_results.json', 'search termination'),
                                src(f'{P56}/phase1x_ev_v1/phase_results.json', 'search termination')])
    # selected plan identity
    pr3 = J(f'{P56}/phase2x_ev_v3/phase_results.json')
    sel = re.findall(r'"chosen_label": "([^"]+)"', json.dumps(pr3))
    put('selected_label', sel, src(f'{P56}/phase2x_ev_v3/phase_results.json', '.../pool/chosen_label'))
    pr1 = J(f'{P56}/phase1x_ev_v1/phase_results.json')
    put('selected_label_05', re.findall(r'"chosen_label": "([^"]+)"', json.dumps(pr1)),
        src(f'{P56}/phase1x_ev_v1/phase_results.json', '.../pool/chosen_label'))
    # case / horizon constants
    nb = 0
    for f in ('data/SRP1/case9/case9_2025.json', 'data/SRP1/case33_1/case33_1_2025.json',
              'data/SRP1/case33_2/case33_2_2025.json', 'data/SRP1/case33_3/case33_3_2025.json'):
        nb += len(J(f)['nodes'])
    put('n_bus', nb, [src(f, '/nodes (count)') for f in ('data/SRP1/case9/case9_2025.json',
                                                          'data/SRP1/case33_1/case33_1_2025.json',
                                                          'data/SRP1/case33_2/case33_2_2025.json',
                                                          'data/SRP1/case33_3/case33_3_2025.json')])
    srp = J('data/SRP1/SRP1.json')
    yrs = srp['Years']
    put('horizon', sum(yrs.values()), src('data/SRP1/SRP1.json', '/Years (sum of block lengths)'))
    put('r_disc', srp['DiscountFactor'], src('data/SRP1/SRP1.json', '/DiscountFactor'))
    put('K', pce['rows']['baseline']['K'], src(pce_p, '/rows/baseline/K'))
    defs = T('definitions.py')
    for nm in ('ENERGY_STORAGE_MAX_ENERGY_STORED', 'ENERGY_STORAGE_MIN_ENERGY_STORED', 'ENERGY_STORAGE_RELATIVE_INIT_SOC'):
        put(nm, float(re.search(rf'^{nm}\s*=\s*([0-9.]+)', defs, re.M).group(1)), src('definitions.py', nm))
    # tables v5 constants R / BAND (frozen record of the reporting rule)
    tv5_p = f'{P56}/manuscript_tables_v5/tables.json'
    tv5 = J(tv5_p)
    put('R', tv5['cells']['R']['value'], src(tv5_p, '/cells/R/value'))
    put('BAND', tv5['cells']['BAND']['value'], src(tv5_p, '/cells/BAND/value'))
    # displaced flexibility (figure data, ms_figures_v3)
    dd_p = f'{P56}/ms_figures_v3/fig_b2_daily_displaced.csv'
    rows = list(csv.DictReader(io.StringIO(T(dd_p))))
    for r_ in rows:
        put(f"disp_{r_['year']}_{r_['day']}", float(r_['displaced_total_mwh']), src(dd_p, f"{r_['year']},{r_['day']},displaced_total_mwh"))
    m25 = max(abs(float(r_['displaced_total_mwh'])) for r_ in rows if r_['year'] == '2025')
    put('disp_2025_max', m25, src(dd_p, 'max |displaced_total_mwh| over 2025 rows'))
    put('disp_2035_min', min(float(r_['displaced_total_mwh']) for r_ in rows if r_['year'] == '2035'),
        src(dd_p, 'min displaced_total_mwh over 2035 rows'))
    return {'R': Rr, 'E': E, 'summary': summary}


def V_(Rr, n):
    return Rr[n][0]


# ----------------------------------------------------------------------------------------------------------------
# manuscript at 0094530
# ----------------------------------------------------------------------------------------------------------------
def audit_manuscript(M, R, V, S):
    O = 'manuscript@0094530'
    K = 1e3
    Mi = 1e6

    @safe
    def a(rid, iid, loc, anchor, k, rn, scale=K, sign=1.0, occ='unique', note=None, magnitude=False, nd=None):
        t = M.token_after(rid, anchor, k, occ)
        return add(O, M, rid, iid, loc, t, V(rn) if rn in R else None, S(rn) if rn in R else [], scale=scale,
                   sign=sign, note=note, magnitude=magnitude, nd=nd)

    @safe
    def pct(rid, iid, loc, anchor, k, rn, occ='unique', note=None, nd=None):
        return a(rid, iid, loc, anchor, k, rn, scale=0.01, occ=occ, note=note, nd=nd)

    @safe
    def claim(rid, iid, loc, anchor, text_value, holds, detail, srcs, rule, occ='unique', note=None, k=None):
        p = M.find(rid, anchor, occ)
        span = (p, p + len(anchor))
        if k is not None:
            t = M.token_after(rid, anchor, k, occ)
            span = (t['start'], t['end'])
        return add_claim(O, M, rid, iid, loc, span, text_value, holds, detail, srcs, rule, note)

    sel_ok = 'n5_y2030_p1_e4' in V('selected_label')

    @safe
    def plan_desc(rid, iid, loc, anchor, ks, occ='unique', plan='n5_y2030_p1_e4'):
        toks = [M.token_after(rid, anchor, k, occ) for k in ks]
        txt = ', '.join(t['raw'] for t in toks)
        m = re.match(r'n(\d)_y(\d{4})_p([\d.]+)_e([\d.]+)', plan)
        exp = {'node': m.group(1), 'year': m.group(2), 'MVA': m.group(3), 'MWh': m.group(4)}
        vals = [str(t['value']) for t in toks]
        holds = all(any(Decimal(v) == Decimal(x) for x in exp.values()) for v in vals) and \
            (plan != 'n5_y2030_p1_e4' or sel_ok)
        for t in toks[1:]:
            M.claimed.append((t['start'], t['end'], iid))
        return add_claim(O, M, rid, iid, loc, (toks[0]['start'], toks[0]['end']), txt, holds,
                         {'plan_label': plan, 'selected_label_in_record': V('selected_label')},
                         S('selected_label'), 'plan descriptor tokens equal the record plan label fields')

    # ---------------- Abstract
    a('abstract', 'MS.abs.108', 'Abstract: 108-bus', 'applied to an integrated ', 0, 'n_bus', scale=1)
    a('abstract', 'MS.abs.15y', 'Abstract: 15-year horizon', 'system over a ', 0, 'horizon', scale=1)
    a('abstract', 'MS.abs.182.4', 'Abstract: net saving', 'total discounted planning cost by ', 0, 'ns_n5')
    pct('abstract', 'MS.abs.15pct', 'Abstract: aging reduces operating savings by', 'reduce the operating-cost savings by ', 0, 'pc_red_total')
    # ---------------- Highlights
    plan_desc('highlights', 'MS.hl.plan', 'Highlights 2: selected unit (MVA, MWh, year)', 'item \\textcolor{blue}{A ', [0, 1, 2])
    a('highlights', 'MS.hl.182.4', 'Highlights 2: net saving', 'total planning cost by ', 0, 'ns_n5')
    claim('highlights', 'MS.hl.half', 'Highlights 3: no storage selected at half the base prices',
          'No storage is selected at half', 'half (0.5x = record 1.0)', V('selected_label_05') == ['x0'] or 'x0' in V('selected_label_05'),
          {'chosen_label_0.5x': V('selected_label_05')}, S('selected_label_05'), 'search result at record level 1.0')
    pct('highlights', 'MS.hl.62', 'Highlights 4: share in networks not hosting the unit', 'item \\textcolor{blue}{', 0, 'share_node79', occ=3)
    pct('highlights', 'MS.hl.15', 'Highlights 5: aging reduces operating savings by', "reduce the plan's operating savings by ", 0, 'pc_red_total')
    # ---------------- Section 4 intro
    pct('sec4', 'MS.4.r', '4 intro: discount rate', 'costs are discounted at ', 0, 'r_disc')
    a('sec4', 'MS.4.15y', '4 intro: horizon', 'costs are discounted at 2\\% over the ', 0, 'horizon', scale=1)
    a('sec4', 'MS.4.R', '4 intro: R', 'resolution of $R=', 0, 'R')
    a('sec4', 'MS.4.band', '4 intro: band', 'exceeding it by less than the ', 0, 'BAND')
    # ---------------- 4.1 + Table 4
    a('sec4', 'MS.4.1.d', '4.1: coordination lowers cost by (MEUR)', 'lowers discounted operating cost by ', 0, 'b_dpt', scale=Mi)
    pct('sec4', 'MS.4.1.pct', '4.1: relative saving (% of independent dispatch)', 'lowers discounted operating cost by 90.9~M\\euro{} (', 0, 'b_pct')
    a('sec4', 'MS.4.1.curt_pt', '4.1: curtailment independent dispatch (GWh)', 'reduces renewable curtailment from ', 0, 'b_curt_pt')
    a('sec4', 'MS.4.1.curt_c', '4.1: curtailment coordinated (GWh)', 'reduces renewable curtailment from ', 1, 'b_curt_c')
    pct('sec4', 'MS.4.1.tso', '4.1: TSO share of the saving', 'Lower TSO and DSO costs account for ', 0, 'b_tso_share')
    pct('sec4', 'MS.4.1.dso', '4.1: DSO share of the saving', 'Lower TSO and DSO costs account for ', 1, 'b_dso_share')
    ns = V('b_nstarts')
    claim('sec4', 'MS.T4.starts', 'Table 4 caption: minima over three solver starts', 'minima over three solver starts',
          'three', ns['price_taker'] == 3 and ns['passive'] == 3, ns, S('b_nstarts'), 'count of q_by_start entries')
    a('sec4', 'MS.T4.c.q', 'Table 4: coordinated cost (MEUR)', 'Coordinated operation                              & ', 0, 'b_qc', scale=Mi)
    a('sec4', 'MS.T4.c.curt', 'Table 4: coordinated curtailment (GWh)', 'Coordinated operation                              & ', 1, 'b_curt_c')
    a('sec4', 'MS.T4.pt.q', 'Table 4: independent dispatch cost (MEUR)', 'Independent DSO dispatch}         & ', 0, 'b_qpt', scale=Mi)
    a('sec4', 'MS.T4.pt.d', 'Table 4: independent dispatch increase (MEUR)', 'Independent DSO dispatch}         & ', 1, 'b_dpt', scale=Mi)
    a('sec4', 'MS.T4.pt.curt', 'Table 4: independent dispatch curtailment (GWh)', 'Independent DSO dispatch}         & ', 2, 'b_curt_pt')
    a('sec4', 'MS.T4.pa.q', 'Table 4: passive DN cost (MEUR)', 'Passive DN operation}             & ', 0, 'b_qpa', scale=Mi)
    a('sec4', 'MS.T4.pa.d', 'Table 4: passive DN increase (MEUR)', 'Passive DN operation}             & ', 1, 'b_dpa', scale=Mi)
    a('sec4', 'MS.T4.pa.curt', 'Table 4: passive DN curtailment (GWh)', 'Passive DN operation}             & ', 2, 'b_curt_pa')
    a('sec4', 'MS.4.1.nonneg', '4.1: nonnegative-import coordinated cost increase (kEUR)', 'raises its cost by only ', 0, 'b_nonneg')
    # ---------------- 4.2 + Table 5
    plan_desc('sec4', 'MS.4.2.plan', '4.2: selected plan (MVA, MWh, node, year)', 'the search selects a single shared ESS of ', [0, 1, 2, 3])
    a('sec4', 'MS.4.2.F0', '4.2: total planning cost without storage (MEUR)', 'whose total planning cost is ', 0, 'F0_1x', scale=Mi)
    plan_desc('sec4', 'MS.T5.capt', 'Table 5 caption: converter alternative (MVA, node, year)', 'Costs and savings of the selected plan and of its ', [0, 1, 2], plan='n5_y2030_p1.25_e4')
    plan_desc('sec4', 'MS.T5.h1', 'Table 5 header: selected plan (MVA, MWh)', '\\shortstack{\\textcolor{blue}{Selected plan}\\\\\\textcolor{blue}{(', [0, 1])
    plan_desc('sec4', 'MS.T5.h2', 'Table 5 header: alternative (MVA, MWh)', '\\shortstack{\\textcolor{blue}{Alternative}\\\\\\textcolor{blue}{(', [0, 1], plan='n5_y2030_p1.25_e4')
    for rowlab, keys, nm in (('{Investment cost}', ('I_n5', 'I_n5p125'), 'I'),
                             ('{Operating savings}', ('opsave_n5', 'opsave_n5p125'), 'opsave'),
                             ('{Terminal credit}', ('TV_n5', 'TV_n5p125'), 'TV'),
                             ('{Net saving}  ', ('ns_n5', 'ns_n5p125'), 'ns'),
                             ('{Net saving without terminal credit$^{\\text{a}}$}', ('nsnc_n5', 'nsnc_n5p125'), 'nsnc')):
        anchor = '\\textcolor{blue}' + rowlab
        occ = 'unique'
        for j, rk in enumerate(keys):
            a('tab5', f'MS.T5.{nm}.{j}', f'Table 5: {nm} ({"selected" if j == 0 else "1.25 MVA"})', anchor, j, rk, occ=occ)
    a('sec4', 'MS.4.2.opsave', '4.2: operating savings', 'Operating savings of ', 0, 'opsave_n5')
    a('sec4', 'MS.4.2.I', '4.2: investment', 'Operating savings of 1\\,076.0~k\\euro{} cover the ', 0, 'I_n5')
    pct('sec4', 'MS.4.2.79', '4.2: DN flexibility share of operating savings', 'Avoided DN flexibility procurement accounts for ', 0, 'dnshare_opsave')
    a('sec4', 'MS.4.2.TV', '4.2: terminal credit', 'With a terminal credit of ', 0, 'TV_n5')
    a('sec4', 'MS.4.2.ns', '4.2: net saving', 'With a terminal credit of 51.1~k\\euro{}, the net saving is ', 0, 'ns_n5')
    pct('sec4', 'MS.4.2.19', '4.2: net saving share of investment', 'the net saving is 182.4~k\\euro{}, or ', 0, 'ns_over_I')
    a('sec4', 'MS.4.2.nsnc', '4.2: net saving without credit', 'still yields a net saving of ', 0, 'nsnc_n5')
    a('sec4', 'MS.4.2.e2p', '4.2: max energy-to-converter ratio (MWh/MVA)', 'energy-to-converter-rating ratio of ', 0, 'max_e2p', scale=1)
    a('sec4', 'MS.4.2.B', '4.2: budget (MEUR)', 'uses most of the ', 0, 'budget', scale=Mi)
    a('sec4', 'MS.4.2.I2025', '4.2: expected discounted cost in 2025 (MEUR)', 'Its expected discounted cost is ', 0, 'I_n5_2025', scale=Mi)
    descriptor(M, 'sec4', 'Its expected discounted cost is 1.27~M\\euro{} in ', [0], 'installation year label (2025)')
    a('sec4', 'MS.4.2.I2030', '4.2: expected discounted cost in 2030 (MEUR)', 'Its expected discounted cost is ', 2, 'I_n5', scale=Mi)
    descriptor(M, 'sec4', 'Its expected discounted cost is 1.27~M\\euro{} in 2025 and 0.94~M\\euro{} in ', [0], 'installation year label (2030)')
    claim('sec4', 'MS.4.2.2030', '4.2: budget makes 2030 the earliest year', 'The budget therefore makes ', '2030',
          V('I_n5_2025') > V('budget') >= V('I_n5'), {'I_2025': V('I_n5_2025'), 'I_2030': V('I_n5'), 'B': V('budget')},
          S('I_n5_2025', 'I_n5', 'budget'), 'I(2025) > B >= I(2030)', k=0)
    a('sec4', 'MS.4.2.conv', '4.2: converter alternative net saving lower by', 'Its net saving is ', 0, 'pair_125_n5')
    descriptor(M, 'sec4', 'At the same node, the ', [0], 'plan descriptor (1.25 MVA)')
    a('sec4', 'MS.4.2.n9', '4.2: node-9 net saving', 'at node~9 gives a net saving of ', 0, 'ns_n9')
    descriptor(M, 'sec4', 'Installing the same unit as the selected plan at node~', [0], 'node label (9)')
    a('sec4', 'MS.4.2.n9d', '4.2: node-9 difference', 'a difference of ', 0, 'pair_n9_n5')
    descriptor(M, 'sec4', 'representative days of 2030 and 2035.\n    The unit', [], '')  # placeholder (no tokens)
    descriptor(M, 'sec4', 'on the summer and winter representative days of ', [0, 1], 'representative-year labels')
    a('sec4', 'MS.4.2.eav2030', '4.2: available energy 2030-34 (MWh)', 'reduces the available energy capacity from ', 0, 'eav_base_2030', scale=1)
    descriptor(M, 'sec4', 'reduces the available energy capacity from 3.51~MWh in ', [0, 1], 'period label 2030--2034')
    a('sec4', 'MS.4.2.eav2035', '4.2: available energy 2035-39 (MWh)', 'reduces the available energy capacity from ', 3, 'eav_base_2035', scale=1)
    descriptor(M, 'sec4', 'reduces the available energy capacity from 3.51~MWh in 2030--2034 to 3.10~MWh in ', [0, 1], 'period label 2035--2039')
    a('sec4', 'MS.4.2.efc1', '4.2: EFC/day 2030-34', 'Daily utilization falls from ', 0, 'efc_base_2030', scale=1)
    a('sec4', 'MS.4.2.efc2', '4.2: EFC/day 2035-39', 'Daily utilization falls from ', 1, 'efc_base_2035', scale=1)
    a('sec4', 'MS.4.2.soh', '4.2: terminal SoH', 'At the end of the horizon, SoH is ', 0, 'soh_base_2035', scale=1)
    a('sec4', 'MS.4.2.minsoh', '4.2: minimum SoH', 'At the end of the horizon, SoH is 0.774, above the minimum of ', 0, 'min_soh', scale=1)
    descriptor(M, 'sec4', 'of the selected unit on the summer and winter representative days of ', [0, 1], 'representative-year labels')
    pct('sec4', 'MS.F.b1.10', 'Fig. (unit operation) caption: lower SoC line', 'Dashed lines mark ', 0, 'ENERGY_STORAGE_MIN_ENERGY_STORED', occ=0)
    pct('sec4', 'MS.F.b1.90', 'Fig. (unit operation) caption: upper SoC line', 'Dashed lines mark 10\\% and ', 0, 'ENERGY_STORAGE_MAX_ENERGY_STORED', occ=0)
    a('sec4', 'MS.4.2.dn2030', '4.2: avoided DN flexibility 2030-34', 'Avoided DN flexibility costs are ', 0, 'dn_n5_2030')
    descriptor(M, 'sec4', 'Avoided DN flexibility costs are 403.1~k\\euro{} in ', [0, 1], 'period label 2030--2034')
    a('sec4', 'MS.4.2.dn2035', '4.2: avoided DN flexibility 2035-39', 'Avoided DN flexibility costs are ', 3, 'dn_n5_2035')
    descriptor(M, 'sec4', 'k\\euro{} in 2030--2034 and 439.6~k\\euro{} in ', [0, 1], 'period label 2035--2039')
    a('sec4', 'MS.4.2.tn2030', '4.2: TN generation saving 2030-34', 'The corresponding TN generation savings are ', 0, 'tn_n5_2030')
    a('sec4', 'MS.4.2.tn2035', '4.2: TN generation saving 2035-39', 'The corresponding TN generation savings are ', 1, 'tn_n5_2035')
    pct('sec4', 'MS.4.2.38', '4.2: node-5 share of avoided flexibility cost', 'The ADN at node~5 accounts for ', 0, 'share_node5')
    descriptor(M, 'sec4', 'The ADN at node~', [0], 'node label (5)')
    pct('sec4', 'MS.4.2.62', '4.2: share in ADNs 7 and 9', 'avoided flexibility cost over the horizon. The remaining ', 0, 'share_node79')
    descriptor(M, 'sec4', 'is saved in the ADNs at nodes~', [0, 1], 'node labels (7, 9)')
    # ---------------- 4.3 + Table 6
    plan_desc('tab6', 'MS.T6.capt', 'Table 6 caption: selected plan (MVA, MWh, node, year)', 'Savings of the selected plan (', [0, 1, 2, 3])
    plan_desc('tab7', 'MS.T7.capt', 'Table 7 caption: selected plan (MVA, MWh, node, year)', 'Net saving of the selected plan (', [0, 1, 2, 3])
    pc_cols = ('A', 'B', 'base')
    for rowlab, pref, nm in (('{Operating savings}                                   & ', 'opsave', 'opsave'),
                             ('{Avoided DN flexibility cost}                    & ', 'dn', 'dn'),
                             ('{Avoided TN generation cost}                     & ', 'tn', 'tn'),
                             ('{Net saving without terminal credit$^{\\text{a}}$}      & ', 'nsnc', 'nsnc'),
                             ('{Terminal credit}                                     & ', 'TV', 'TV'),
                             ('{Net saving with terminal credit}                     & ', 'nswc', 'nswc')):
        for j, col in enumerate(pc_cols):
            key = {('dn', 'base'): 'dn_n5', ('tn', 'base'): 'tn_n5', ('TV', 'base'): 'TV_n5',
                   ('nswc', 'base'): 'ns_n5', ('opsave', 'base'): 'opsave_n5',
                   ('nsnc', 'base'): 'nsnc_n5', ('nsnc', 'B'): 'nsnc_C', ('nsnc', 'A'): 'nsnc_A'}.get((pref, col), f'{pref}_{col}')
            a('tab6', f'MS.T6.{nm}.{col}', f'Table 6: {nm} ({col})', '\\textcolor{blue}' + rowlab, j, key)
    for rowlab, pref in (('{Equivalent full cycles per day$^{\\text{b}}$}          & ', 'efc'),
                         ('{SoH at the end of the period$^{\\text{b}}$}            & ', 'soh')):
        j = 0
        for col in ('A', 'B', 'base'):
            for yr in ('2030', '2035'):
                a('tab6', f'MS.T6.{pref}.{col}.{yr}', f'Table 6: {pref} ({col}, {yr})', '\\textcolor{blue}' + rowlab, j, f'{pref}_{col}_{yr}', scale=1)
                j += 1
    claim('sec4', 'MS.T6.fa', 'Table 6 footnote a: no-credit operating savings differ by less than 1 kEUR',
          'differ from those of the first row by less than ', '< 1 kEUR',
          V('pc_BC_opdiff') < 1e3 and V('pc_base_notv_opdiff') < 1e3,
          {'cycling_only_B_minus_C': V('pc_BC_opdiff'), 'baseline_minus_notv': V('pc_base_notv_opdiff')},
          S('pc_BC_opdiff', 'pc_base_notv_opdiff'), 'both |difference| < 1,000 EUR', k=0)
    descriptor(M, 'sec4', '$^{\\text{b}}$Values for the ', [0, 1, 2, 3], 'period labels')
    a('sec4', 'MS.4.3.opA', '4.3: operating savings no aging', 'The operating savings of the selected plan are ', 0, 'opsave_A')
    a('sec4', 'MS.4.3.opB', '4.3: operating savings cycling only', 'The operating savings of the selected plan are ', 1, 'opsave_B')
    a('sec4', 'MS.4.3.opC', '4.3: operating savings C&C', 'The operating savings of the selected plan are ', 2, 'opsave_n5')
    pct('sec4', 'MS.4.3.7', '4.3: cycling aging reduction', 'Cycling aging thus reduces them by ', 0, 'pc_red_cyc')
    pct('sec4', 'MS.4.3.8', '4.3: calendar further reduction', 'Cycling aging thus reduces them by 7\\%, and calendar aging by a further ', 0, 'pc_red_cal')
    pct('sec4', 'MS.4.3.15', '4.3: total reduction', 'which amounts to a total reduction of ', 0, 'pc_red_total')
    a('sec4', 'MS.4.3.ncA', '4.3: net saving w/o credit no aging', 'without terminal credit, it falls from ', 0, 'nsnc_A')
    a('sec4', 'MS.4.3.ncC', '4.3: net saving w/o credit cycling only', 'without terminal credit, it falls from ', 1, 'nsnc_C')
    a('sec4', 'MS.4.3.ncB', '4.3: net saving w/o credit C&C', 'without terminal credit, it falls from ', 2, 'nsnc_n5')
    claim('sec4', 'MS.4.3.half', '4.3: less than half of the net saving', 'but with less than half of the net saving',
          'less than half', V('nsnc_n5') / V('nsnc_A') < 0.5, {'ratio': V('nsnc_n5') / V('nsnc_A')},
          S('nsnc_n5', 'nsnc_A'), 'nsnc(C&C) / nsnc(no aging) < 0.5')
    a('sec4', 'MS.4.3.soh2030', '4.3: SoH end 2030-34', 'the SoH of the unit is ', 0, 'soh_base_2030', scale=1)
    descriptor(M, 'sec4', 'the SoH of the unit is 0.878 at the end of the ', [0, 1], 'period label 2030--2034')
    a('sec4', 'MS.4.3.soh2035', '4.3: SoH end of horizon', 'at the end of the 2030--2034 period and ', 0, 'soh_base_2035', scale=1)
    a('sec4', 'MS.4.3.minsoh', '4.3: minimum SoH', 'so the minimum of ', 0, 'min_soh', scale=1)
    a('sec4', 'MS.4.3.efcA', '4.3: EFC no aging', 'reduces utilization, from ', 0, 'efc_A_2030', scale=1,
      note='text gives one value for both periods; record 2030 and 2035 values checked separately (MS.4.3.efcA2)')
    t = M.token_after('sec4', 'reduces utilization, from ', 0)
    add(O, M, 'sec4', 'MS.4.3.efcA2', '4.3: EFC no aging (2035-39 period)', t, V('efc_A_2035'), S('efc_A_2035'), scale=1)
    a('sec4', 'MS.4.3.efcC1', '4.3: EFC C&C 2030-34', 'equivalent full cycles per day without aging to ', 0, 'efc_base_2030', scale=1)
    a('sec4', 'MS.4.3.efcC2', '4.3: EFC C&C 2035-39', 'equivalent full cycles per day without aging to ', 1, 'efc_base_2035', scale=1)
    a('sec4', 'MS.4.3.efcB1', '4.3: EFC cycling only 2030-34', 'the unit performs ', 0, 'efc_B_2030', scale=1)
    a('sec4', 'MS.4.3.efcB2', '4.3: EFC cycling only 2035-39', 'the unit performs ', 1, 'efc_B_2035', scale=1)
    a('sec4', 'MS.F.soh.min', 'Fig. (SoH selected unit) caption: minimum SoH', 'The dash-dotted line marks the minimum SoH of ', 0, 'min_soh', scale=1, occ=0)
    a('sec4', 'MS.4.3.tvC', '4.3: credit C&C', 'it increases from ', 0, 'TV_n5')
    a('sec4', 'MS.4.3.tvB', '4.3: credit cycling only', 'it increases from ', 1, 'TV_B')
    a('sec4', 'MS.4.3.tvA', '4.3: credit no aging', 'it increases from ', 2, 'TV_A')
    a('sec4', 'MS.4.3.nswB', '4.3: net saving with credit cycling only', 'With the credit included, the net saving would be ', 0, 'nswc_B')
    a('sec4', 'MS.4.3.nswA', '4.3: net saving with credit no aging', 'With the credit included, the net saving would be ', 1, 'nswc_A')
    a('sec4', 'MS.4.3.nswC', '4.3: net saving with credit C&C', 'With the credit included, the net saving would be ', 2, 'ns_n5')
    plan_desc('sec4', 'MS.4.3.ru', '4.3: reference unit (MVA, MWh, node, year)', 'for the reference unit of ', [0, 1, 2, 3], plan='n7_y2025_p0.25_e1')
    pct('sec4', 'MS.4.3.21', '4.3: reference unit reduction', 'cycling and calendar aging reduce the operating savings by ', 0, 'ru_red_total')
    # ---------------- 4.4 + Table 7
    a('sec4', 'MS.T7.base', 'Table 7: base case', '\\textcolor{blue}{Base case}                                         & ', 0, 'ns_n5')
    for lab, rk, lvl in (('0.5 times the base prices}                    & ', 'ns_n5_05', '0.5'),
                         ('0.75 times the base prices}                   & ', 'ns_n5_075', '0.75'),
                         ('1.5 times the base prices}                    & ', 'ns_n5_15', '1.5')):
        a('sec4', f'MS.T7.{lvl}', f'Table 7: {lvl}x', lab, 0, rk)
    a('sec4', 'MS.T7.sp', 'Table 7: scenario set', 'Scenario set instead of expected profiles}    & ', 0, 'sp_ns_n5')
    a('sec4', 'MS.T7.nc', 'Table 7: no terminal credit', 'No terminal credit}                           & ', 0, 'nsnc_n5')
    a('sec4', 'MS.T7.alt.lo', 'Table 7: alternative conventions, low', 'Alternative conventions}                      & ', 0, 'tv_alt_min')
    a('sec4', 'MS.T7.alt.hi', 'Table 7: alternative conventions, high', 'Alternative conventions}                      & ', 1, 'tv_alt_max')
    a('sec4', 'MS.T7.5', 'Table 7: 5%', '5\\%}                                          & ', 0, 'dr_n5_5')
    a('sec4', 'MS.T7.8', 'Table 7: 8%', '8\\%}                                          & ', 0, 'dr_n5_8')
    pct('sec4', 'MS.T7.fa', 'Table 7 footnote: operation fixed at the 2% evaluation', 'Operation fixed at the ', 0, 'r_disc')
    a('sec4', 'MS.4.4.05', '4.4: cost increase at half the prices', 'would increase total planning cost by ', 0, 'ns_n5_05', sign=-1)
    a('sec4', 'MS.4.4.nbmin', '4.4: five lowest-cost neighbours, low', 'The five lowest-cost neighbors raise cost by ', 0, 'nb_min')
    a('sec4', 'MS.4.4.nbmax', '4.4: five lowest-cost neighbours, high', 'The five lowest-cost neighbors raise cost by ', 1, 'nb_max')
    descriptor(M, 'sec4', '\n    At ', [0], 'price-level label 0.75x', occ=0)
    a('sec4', 'MS.4.4.075', '4.4: cost increase at 0.75x', 'the selected plan still raises cost by ', 0, 'ns_n5_075', sign=-1)
    descriptor(M, 'sec4', 'changes sign between the two tested price levels, $', [0, 1], 'price-level labels 0.75x, 1x')
    descriptor(M, 'sec4', 'base prices, its net saving rises', [], '')
    descriptor(M, 'sec4', 'At 1.5 times the base prices, its net saving rises', [], '')
    descriptor(M, 'sec4', '\n    At ', [0], 'price-level label 1.5x', occ=1)
    a('sec4', 'MS.4.4.15', '4.4: net saving at 1.5x', 'its net saving rises to ', 0, 'ns_n5_15')
    hi15 = max(V('ns_n5_15'), V('ns_n5p125_15'), V('ns_n9_15'), V('ns_n7_15')) == V('ns_n5_15')
    claim('sec4', 'MS.4.4.15hi', '4.4: highest among the four fixed plans at 1.5x', 'the highest among the four fixed plans',
          'highest of four', hi15, {k: V(k) for k in ('ns_n5_15', 'ns_n5p125_15', 'ns_n9_15', 'ns_n7_15')},
          S('ns_n5_15', 'ns_n5p125_15', 'ns_n9_15', 'ns_n7_15'), 'numerically highest (resolution not implied)',
          note='1.25 MVA plan is 1.19 kEUR lower (< R, not resolved); the text says "highest", not "resolved"')
    a('sec4', 'MS.4.4.sp', '4.4: scenario-set net saving', 'Under the scenario set, the selected plan yields a net saving of ', 0, 'sp_ns_n5')
    pct('sec4', 'MS.4.4.11', '4.4: scenario set relative lower', 'Under the scenario set, the selected plan yields a net saving of 163.0~k\\euro{}, ', 0, 'sp_rel_lower')
    a('sec4', 'MS.4.4.dnE', '4.4: avoided DN flexibility EV', 'Avoided DN flexibility costs fall from ', 0, 'dn_n5')
    a('sec4', 'MS.4.4.dnS', '4.4: avoided DN flexibility SP', 'Avoided DN flexibility costs fall from ', 1, 'sp_dn')
    a('sec4', 'MS.4.4.tvE', '4.4: credit EV', 'the terminal credit falls from ', 0, 'TV_n5')
    a('sec4', 'MS.4.4.tvS', '4.4: credit SP', 'the terminal credit falls from ', 1, 'sp_TV')
    a('sec4', 'MS.4.4.tnE', '4.4: avoided TN EV', 'while avoided TN generation costs rise from ', 0, 'tn_n5')
    a('sec4', 'MS.4.4.tnS', '4.4: avoided TN SP', 'while avoided TN generation costs rise from ', 1, 'sp_tn')
    a('sec4', 'MS.4.4.rlo', '4.4: TV conventions range low (no credit)', 'The saving ranges from ', 0, 'nsnc_n5')
    a('sec4', 'MS.4.4.rhi', '4.4: TV conventions range high ((v))', 'The saving ranges from ', 1, 'tv_v_reopt')
    claim('sec4', 'MS.4.4.rmax', '4.4: (v) is the largest of the examined conventions', 'when the energy-capacity credit uses remaining calendar life alone',
          'largest', V('tv_v_reopt') >= V('tv_alt_max'), {'v': V('tv_v_reopt'), 'max_alt': V('tv_alt_max')},
          S('tv_v_reopt'), '(v) re-optimised >= every other convention value')
    descriptor(M, 'sec4', 'The discount-rate sensitivity revalues the costs obtained at ', [0], 'discount-rate label 2%')
    a('sec4', 'MS.4.4.dr5', '4.4: net saving at 5%', 'The selected plan saves ', 0, 'dr_n5_5')
    descriptor(M, 'sec4', 'The selected plan saves 85.7~k\\euro{} at ', [0], 'discount-rate label 5%')
    a('sec4', 'MS.4.4.dr8', '4.4: net saving at 8%', 'The selected plan saves ', 2, 'dr_n5_8')
    descriptor(M, 'sec4', 'k\\euro{} at 5\\% and 22.7~k\\euro{} at ', [0], 'discount-rate label 8%')
    claim('sec4', 'MS.4.4.dr0', '4.4: at 0% the investment exceeds the budget', 'At 0\\%, the lowest rate tested, its investment cost exceeds the budget',
          '0%: I > B', V('dr_I_n5_0') > V('budget'), {'I_0pct': V('dr_I_n5_0'), 'B': V('budget')},
          S('dr_I_n5_0', 'budget'), 'I(0 %) > budget')
    # ---------------- 4.5
    a('sec4', 'MS.4.5.evals', '4.5: plan evaluations (main campaign)', 'The main computational campaign comprised ', 0, 'acc_evals', scale=1)
    a('sec4', 'MS.4.5.runs', '4.5: runs', 'The main computational campaign comprised ', 1, 'acc_runs', scale=1)
    a('sec4', 'MS.4.5.h', '4.5: hours', 'The main computational campaign comprised ', 2, 'acc_h', scale=1)
    claim('sec4', 'MS.4.5.hw', '4.5: hardware (Mac Studio, Apple M2 Max)', 'on a Mac Studio with an Apple M2~Max processor',
          'Mac Studio, Apple M2 Max', ('Apple M2 Max' == V('hw_cpu')) and any('Mac Studio' in x for x in V('hw_model')),
          {'cpu': V('hw_cpu'), 'model': V('hw_model')}, S('hw_cpu', 'hw_model'), 'string equality (sysctl read 2026-12-03)')
    a('sec4', 'MS.4.5.cores', '4.5: cores', 'Apple M2~Max processor (', 0, 'hw_ncpu', scale=1)
    a('sec4', 'MS.4.5.mem', '4.5: memory (GB)', 'Apple M2~Max processor (', 1, 'hw_mem_gib', scale=1,
      note='record hw.memsize = 34,359,738,368 bytes = 32 GiB (34.4 GB decimal); text "32 GB"')
    claim('sec4', 'MS.4.5.four', '4.5: four further evaluations', 'Four further evaluations', 'Four', V('acc_c_evals') == 4,
          {'n': V('acc_c_evals')}, S('acc_c_evals'), 'count')
    a('sec4', 'MS.4.5.ch', '4.5: completion hours', 'to complete Table~\\ref{tab:res_value_ladder} took ', 0, 'acc_c_h', scale=1)
    claim('sec4', 'MS.4.5.three', '4.5: three evaluations (Part C)', 'Three evaluations of the selected plan', 'Three',
          V('pc_n_evals') == 3, {'n': V('pc_n_evals')}, S('pc_n_evals'), 'count')
    a('sec4', 'MS.4.5.pch', '4.5: Part C hours (launch wall)', 'alternative aging settings took a further ', 0, 'pc_wall_h', scale=1)
    t = M.token_after('sec4', 'alternative aging settings took a further ', 0)
    add(O, M, 'sec4', 'MS.4.5.pchq', '4.5: Part C hours (queue-log bracket)', t, V('pc_queue_h'), S('pc_queue_h'), scale=1)
    a('sec4', 'MS.4.5.p1', '4.5: distinct plans at base prices', 'At the base prices, the search evaluated ', 0, 'acc_1x_plans', scale=1)
    a('sec4', 'MS.4.5.h1', '4.5: hours at base prices', 'At the base prices, the search evaluated ', 1, 'acc_1x_h', scale=1)
    a('sec4', 'MS.4.5.p05', '4.5: plans at half prices', 'At half these prices, it evaluated ', 0, 'acc_05_plans', scale=1)
    a('sec4', 'MS.4.5.h05', '4.5: hours at half prices', 'At half these prices, it evaluated ', 1, 'acc_05_h', scale=1)
    tm = V('search_terms')
    claim('sec4', 'MS.4.5.poll', '4.5: both searches retained the initial incumbent after a complete poll',
          'Both searches retained their initial incumbent after a complete poll', 'complete poll, no move',
          all(v['complete_poll_no_accepted_candidate'] for v in tm.values()), tm, S('search_terms'),
          'phase_results termination complete_poll_no_accepted_candidate')
    a('sec4', 'MS.4.5.K', '4.5: coordination cycles', 'An expected-profile evaluation with ', 0, 'K', scale=1)
    a('sec4', 'MS.4.5.ehmin', '4.5: EV evaluation hours, low', 'coordination cycles takes ', 0, 'ev_child_h_min', scale=1)
    a('sec4', 'MS.4.5.ehmax', '4.5: EV evaluation hours, high', 'coordination cycles takes ', 1, 'ev_child_h_max', scale=1)
    claim('sec4', 'MS.4.5.five', '4.5: up to five evaluations in parallel', 'with up to five evaluations run in parallel',
          'up to five', V('ev_max_parallel') == 5, {'max_evaluations_per_launch': V('ev_max_parallel')},
          S('ev_max_parallel'), 'max evaluations per EV launch record (launched concurrently) == 5')
    a('sec4', 'MS.4.5.sphmin', '4.5: scenario-set hours, low', 'An evaluation under the full scenario set takes ', 0, 'sp_child_h_min', scale=1, nd=0)
    a('sec4', 'MS.4.5.sphmax', '4.5: scenario-set hours, high', 'An evaluation under the full scenario set takes ', 1, 'sp_child_h_max', scale=1, nd=0)
    a('sec4', 'MS.4.5.gb', '4.5: scenario-set memory (about, GB)', 'uses about ', 0, 'sp_rss_gb_mean', scale=1,
      note='mean child peak RSS over the three SP evaluations in GB (1e9 B); in GiB the same is 15.3')
    for j, (rn, exp) in enumerate((('cal_rel_A', -7), ('cal_rel_B', -6))):
        anchor = 'relative differences of $' if j == 0 else 'relative differences of $2\\times10^{-7}$ and $'
        p = M.find('sec4', anchor, 'unique') + len(anchor)
        m = re.match(r'(\d+)\\times10\^\{-(\d+)\}', M.text[p:])
        mant, e_ = int(m.group(1)), -int(m.group(2))
        x = V(rn)
        rec_m = round(x / 10 ** e_)
        span = (p, p + m.end())
        holds = (rec_m == mant)
        add_claim(O, M, 'sec4', f'MS.4.5.rel{j}', f'4.5: coordinated vs centralized relative difference {j + 1}', span,
                  f'{mant}x10^{e_}', holds, {'record': x, 'rounded_1sig': f'{rec_m}x10^{e_}'}, S(rn),
                  '1 significant digit at the written exponent')
    claim('sec4', 'MS.4.5.two', '4.5: two representative days', 'on two representative days', 'two', True,
          {'blocks': ['A 2025|Winter', 'B 2035|Summer']}, S('cal_rel_A', 'cal_rel_B'), 'count of calibration blocks')
    # ---------------- 4.6
    claim('sec4', 'MS.4.6.half', '4.6 (ii): no investment at half the base prices', 'no investment is selected at half the base prices',
          'half', 'x0' in V('selected_label_05'), {'chosen_label_0.5x': V('selected_label_05')}, S('selected_label_05'), 'search result')
    descriptor(M, 'sec4', 'whereas the net saving more than doubles at ', [0], 'price-level label 1.5x')
    claim('sec4', 'MS.4.6.double', '4.6 (ii): net saving more than doubles at 1.5x', 'the net saving more than doubles',
          'ratio > 2', V('ratio_15_over_1') > 2, {'ratio': V('ratio_15_over_1')}, S('ratio_15_over_1'), 'ratio > 2')
    pct('sec4', 'MS.4.6.62', '4.6 (iii): 62%', 'among the three distribution networks, since ', 0, 'share_node79')
    claim('sec4', 'MS.4.6.2030', '4.6 (iv): 2030 the earliest affordable year', 'the installation year is determined by the budget, ',
          '2030', V('I_n5_2025') > V('budget') >= V('I_n5'), {'I_2025': V('I_n5_2025'), 'I_2030': V('I_n5')},
          S('I_n5_2025', 'I_n5', 'budget'), 'I(2025) > B >= I(2030)', k=0)
    pct('sec4', 'MS.4.6.15', '4.6 (v): 15%', 'reduce the operating savings of the selected plan by ', 0, 'pc_red_total')
    a('sec4', 'MS.4.6.ncA', '4.6 (v): 323.3', 'its net saving without terminal credit from ', 0, 'nsnc_A', occ=0)
    a('sec4', 'MS.4.6.ncC', '4.6 (v): 131.8', 'its net saving without terminal credit from ', 1, 'nsnc_n5', occ=0)
    claim('sec4', 'MS.4.6.8', '4.6 (vi): positive for discount rates up to 8%', 'for discount rates of up to ', '8%',
          V('dr_n5_8') > 0 and V('dr_n5_5') > 0, {'5%': V('dr_n5_5'), '8%': V('dr_n5_8')}, S('dr_n5_8'),
          'fixed-operation net saving > 0 at 5 % and 8 %', k=0, occ=0)
    # ---------------- 4.7
    a('sec4', 'MS.4.7.108', '4.7: 108-bus', 'The case study covers one ', 0, 'n_bus', scale=1)
    # ---------------- Conclusions
    a('concl', 'MS.C.108', 'Conclusions: 108-bus', 'In the ', 0, 'n_bus', scale=1)
    plan_desc('concl', 'MS.C.plan', 'Conclusions: selected plan (MVA, MWh, node, year)', 'the search selected a ', [0, 1, 2, 3])
    a('concl', 'MS.C.182', 'Conclusions: net saving', 'with a net saving of ', 0, 'ns_n5')
    descriptor(M, 'concl', 'while at ', [0], 'price-level label 1.5x')
    claim('concl', 'MS.C.double', 'Conclusions: more than doubled at 1.5x', 'the net saving of the selected plan more than doubled',
          'ratio > 2', V('ratio_15_over_1') > 2, {'ratio': V('ratio_15_over_1')}, S('ratio_15_over_1'), 'ratio > 2')
    a('concl', 'MS.C.sp', 'Conclusions: scenario set net saving', 'Under the scenario set, the net saving was ', 0, 'sp_ns_n5')
    pct('concl', 'MS.C.11', 'Conclusions: 11% lower', 'Under the scenario set, the net saving was 163.0~k\\euro{}, ', 0, 'sp_rel_lower')
    claim('concl', 'MS.C.8', 'Conclusions: up to 8%', 'at discount rates of up to ', '8%', V('dr_n5_8') > 0,
          {'8%': V('dr_n5_8')}, S('dr_n5_8'), 'fixed-operation net saving > 0 at 8 %', k=0)
    pct('concl', 'MS.C.15', 'Conclusions: 15%', 'cycling and calendar aging reduced operating savings by ', 0, 'pc_red_total')
    a('concl', 'MS.C.ncA', 'Conclusions: 323.3', 'the net saving without terminal credit from ', 0, 'nsnc_A')
    a('concl', 'MS.C.ncC', 'Conclusions: 131.8', 'the net saving without terminal credit from ', 1, 'nsnc_n5')
    pct('concl', 'MS.C.21', 'Conclusions: 21% (reference unit)', 'the reduction in operating savings was ', 0, 'ru_red_total')
    pct('concl', 'MS.C.12.2', 'Conclusions: 12.2%', 'coordinated operation reduced operating costs by ', 0, 'b_pct')
    # ---------------- Table C.1
    for j, lvl in enumerate(('05', '075', '1x', '15')):
        a('tabC1', f'MS.C1.F0.{lvl}', f'Table C.1: F(0) at {lvl}', 'Without storage, total cost (M\\euro{})}} & ', j,
          {'1x': 'F0_1x'}.get(lvl, f'F0_{lvl}'), scale=Mi)
    descriptor(M, 'tabC1', '\\textcolor{blue}{', [0], 'price-level label 0.5x', occ=8)
    for plan, nm, rowanchor in (('n5_y2030_p1_e4', 'n5', '1.00    & 4.00 & 5 & 2030$^{\\text{a}}$ & '),
                                ('n5_y2030_p1.25_e4', 'n5p125', '1.25    & 4.00 & 5 & 2030              & '),
                                ('n9_y2030_p1_e4', 'n9', '1.00    & 4.00 & 9 & 2030              & '),
                                ('n7_y2025_p0.25_e1', 'n7', '0.25    & 1.00 & 7 & 2025$^{\\text{b}}$ & ')):
        p = M.find('tabC1', rowanchor)
        toks = tokens2(M.text, p, p + len(rowanchor))
        m = re.match(r'n(\d)_y(\d{4})_p([\d.]+)_e([\d.]+)', plan)
        exp = [Decimal(m.group(3)), Decimal(m.group(4)), Decimal(m.group(1)), Decimal(m.group(2))]
        add_claim(O, M, 'tabC1', f'MS.C1.plan.{nm}', f'Table C.1: plan columns ({plan})', (p, p + len(rowanchor)),
                  ' / '.join(t['raw'] for t in toks), [t['value'] for t in toks] == exp, plan,
                  [src(f'{P56}/manuscript_tables_v5/tables.json', 'plan labels')], 'MVA, MWh, node, year == label')
        for t in toks:
            M.claimed.append((t['start'], t['end'], f'MS.C1.plan.{nm}'))
        for j, lvl in enumerate(('05', '075', '1x', '15')):
            rk = f'ns_{nm}' if lvl == '1x' else f'ns_{nm}_{lvl}'
            a('tabC1', f'MS.C1.{nm}.{lvl}', f'Table C.1: {plan} at {lvl}', rowanchor, j, rk)
    # header price-level labels of C.1 and the caption have no other numbers than labels
    # ---------------- Table C.2
    for lab, keys, nm in (('Avoided DN flexibility cost}   & ', ('dn_n5', 'sp_dn'), 'dn'),
                          ('Avoided TN generation cost}    & ', ('tn_n5', 'sp_tn'), 'tn'),
                          ('Terminal credit}               & ', ('TV_n5', 'sp_TV'), 'tv'),
                          ('Investment cost}               & ', ('I_n5', 'sp_I'), 'I')):
        for j, rk in enumerate(keys):
            a('tabC2', f'MS.C2.{nm}.{j}', f'Table C.2: {nm} ({"EV" if j == 0 else "SP"})', lab, j, rk)
    a('tabC2', 'MS.C2.ns.0', 'Table C.2: net saving EV (selected)', 'Net saving}                    & ', 0, 'ns_n5', occ=0)
    a('tabC2', 'MS.C2.ns.1', 'Table C.2: net saving SP (selected)', 'Net saving}                    & ', 1, 'sp_ns_n5', occ=0)
    a('tabC2', 'MS.C2.ru.0', 'Table C.2: net saving EV (reference unit)', 'Net saving}                    & ', 0, 'ns_n7', occ=1)
    a('tabC2', 'MS.C2.ru.1', 'Table C.2: net saving SP (reference unit)', 'Net saving}                    & ', 1, 'sp_ns_n7', occ=1)
    a('tabC2', 'MS.C2.pen', 'Table C.2 footnote: penalty term (about, EUR)', 'a small penalty term (about ', 0, 'sp_pen', scale=1,
      note='avoided detector-penalty total (x0 - plan) under the scenario set')
    # ---------------- Table C.3
    for lab, k0, k1, nm in (('\\eqref{eq:salvage_credit}}\n        & ', 'ns_n5', 'pair_125_n5', 'i'),
                            ('Remaining-life fraction only}\n        & ', 'tv_iii_reopt', 'tvpair_iii', 'iii'),
                            ('(i) plus converter residual value}\n        & ', 'tv_iv_exact', 'tvpair_iv', 'iv'),
                            ('(iii) plus converter residual value}\n        & ', 'tv_v_reopt', 'tvpair_v', 'v'),
                            ('No terminal credit}\n        & ', 'nsnc_n5', 'pair_125_n5_notv', 'nc')):
        a('tabC3', f'MS.C3.{nm}.ns', f'Table C.3: ({nm}) net saving', lab, 0, k0)
        a('tabC3', f'MS.C3.{nm}.pair', f'Table C.3: ({nm}) 1.25 MVA minus selected', lab, 1, k1)
    a('tabC3', 'MS.C3.ii.lo', 'Table C.3: (ii) low', 'Smaller of the two fractions}\n        & ', 0, 'tv_ii_lo')
    a('tabC3', 'MS.C3.ii.hi', 'Table C.3: (ii) high', 'Smaller of the two fractions}\n        & ', 1, 'tv_ii_hi')
    # ---------------- Table C.4
    for rate in (0, 2, 5, 8):
        lab = f'{rate}\\% & '
        a('tabC4', f'MS.C4.n5.{rate}', f'Table C.4: selected plan at {rate}%', lab, 0, 'ns_n5' if rate == 2 else f'dr_n5_{rate}')
        a('tabC4', f'MS.C4.ru.{rate}', f'Table C.4: reference unit at {rate}%', lab, 1, 'ns_n7' if rate == 2 else f'dr_ru_{rate}')
    a('tabC4', 'MS.C4.I0', 'Table C.4 footnote: investment at 0% (MEUR)', 'Inadmissible: investment cost of ', 0, 'dr_I_n5_0', scale=Mi)
    pct('tabC4', 'MS.C4.capt', 'Table C.4 caption: operation fixed at the 2% evaluations', 'with operation fixed at the ', 0, 'r_disc')
    # ---------------- Table C.5
    for lab, nm in (('No aging                   & ', 'none'), ('Cycling aging only         & ', 'cyc'),
                    ('Cycling and calendar aging & ', 'cc')):
        a('tabC5', f'MS.C5.{nm}.val', f'Table C.5: {nm} operating savings', lab, 0, f'ru_value_{nm}')
        a('tabC5', f'MS.C5.{nm}.ns', f'Table C.5: {nm} net saving', lab, 1, f'ru_ns_{nm}')
        a('tabC5', f'MS.C5.{nm}.efc', f'Table C.5: {nm} EFC/day', lab, 2, f'ru_efc_{nm}', scale=1)
        a('tabC5', f'MS.C5.{nm}.ae', f'Table C.5: {nm} available energy ratio', lab, 3, f'ru_ae_{nm}', scale=1)
        a('tabC5', f'MS.C5.{nm}.minsoh', f'Table C.5: {nm} min SoH', lab, 4, f'ru_minsoh_{nm}', scale=1)


# ----------------------------------------------------------------------------------------------------------------
# S9 of the draft
# ----------------------------------------------------------------------------------------------------------------
def audit_s9(D, R, V, S):
    O = 'supplement S9'
    K = 1e3

    @safe
    def a(iid, loc, anchor, k, rn, scale=K, sign=1.0, occ='unique', note=None):
        t = D.token_after('s9', anchor, k, occ)
        return add(O, D, 's9', iid, loc, t, V(rn), S(rn), scale=scale, sign=sign, note=note)

    @safe
    def claim(iid, loc, anchor, text_value, holds, detail, srcs, rule, occ='unique', k=None):
        p = D.find('s9', anchor, occ)
        span = (p, p + len(anchor))
        if k is not None:
            t = D.token_after('s9', anchor, k, occ)
            span = (t['start'], t['end'])
        return add_claim(O, D, 's9', iid, loc, span, text_value, holds, detail, srcs, rule)

    a('S9.intro.K', 'S9 intro: 300 coordination cycles', 'evaluations at the base flexibility prices (1$\\times$) after ', 0, 'K', scale=1)
    descriptor(D, 's9', 'the selected plan is ', [0, 1, 2, 3], 'plan descriptor 1 MVA/4 MWh, node 5, 2030 (checked in S9.T17 rows via E-records)')
    descriptor(D, 's9', 'All results are expected-profile evaluations at the base flexibility prices (', [0], 'price-level label 1x')
    descriptor(D, 's9', 'representative days of ', [0, 1], 'representative-year labels', occ=0)
    a('S9.intro.50', 'S9: each day starts and ends at 50% of available energy', 'Each day starts and ends at ', 0,
      'ENERGY_STORAGE_RELATIVE_INIT_SOC', scale=0.01)
    descriptor(D, 's9', 'and the price level 0.75', [], '')
    for i, season in enumerate(('spring', 'summer', 'autumn', 'winter')):
        cap = f'on the {season} representative day of '
        descriptor(D, 's9', 'net active power (bottom, positive when charging) of the selected unit ' + cap, [0, 1],
                   'representative-year labels')
        anchor = f'selected unit {cap}2030 and 2035. Dashed lines mark '
        a(f'S9.F{17 + i}.10', f'S9 Fig ({season}) caption: lower line', anchor, 0, 'ENERGY_STORAGE_MIN_ENERGY_STORED', scale=0.01)
        a(f'S9.F{17 + i}.90', f'S9 Fig ({season}) caption: upper line', anchor, 1, 'ENERGY_STORAGE_MAX_ENERGY_STORED', scale=0.01)
        a(f'S9.F{17 + i}.e30', f'S9 Fig ({season}) caption: available energy 2030-34', anchor, 2, 'eav_base_2030', scale=1)
        descriptor(D, 's9', anchor + '10\\,\\% and 90\\,\\% of the available energy of each planning period (3.51~MWh in ', [0, 1], 'period label')
        a(f'S9.F{17 + i}.e35', f'S9 Fig ({season}) caption: available energy 2035-39', anchor, 5, 'eav_base_2035', scale=1)
        descriptor(D, 's9', anchor + '10\\,\\% and 90\\,\\% of the available energy of each planning period (3.51~MWh in 2030--2034 and 3.10~MWh in ', [0, 1], 'period label')
    descriptor(D, 's9', 'procured in the three ADNs on the representative days of ', [0], 'year label 2035')
    a('S9.disp.006', 'S9: largest 2025 daily difference (MWh)', 'in 2025, before the unit is installed (', 0, 'disp_2025_max', scale=1)
    descriptor(D, 's9', 'largest daily difference between the two solutions in ', [0], 'year label 2025')
    claim('S9.disp.10x', 'S9: daily totals more than ten times the 2025 difference', 'The daily totals displaced by the unit are more than ten times',
          'more than ten times', V('disp_2035_min') > 10 * V('disp_2025_max'),
          {'min_2035': V('disp_2035_min'), 'max_abs_2025': V('disp_2025_max')}, S('disp_2035_min', 'disp_2025_max'),
          'min 2035 daily total > 10 x max |2025 daily total|')
    for season, nm in (('spring', 'Spring'), ('summer', 'Summer'), ('autumn', 'Autumn'), ('winter', 'Winter')):
        cap = f'(nodes~5, 7 and~9, summed) on the {season} representative day of '
        descriptor(D, 's9', 'procured hourly in the three ADNs ' + cap.split(' on')[0][:1], [], '')
        descriptor(D, 's9', 'Downward active-power flexibility procured hourly in the three ADNs (nodes~', [0, 1, 2], 'node labels',
                   occ=['spring', 'summer', 'autumn', 'winter'].index(season))
        descriptor(D, 's9', cap, [0], 'year label 2035')
        a(f'S9.disp.{nm}', f'S9 Fig (displaced, {season}): MWh displaced', f'{cap}2035, without storage and with the selected unit (top), and the flexibility displaced by the unit (bottom). The figure compares two separately coordinated solutions, so the hourly differences are not individually resolved. The unit displaces ', 0, f'disp_2035_{nm}', scale=1)
    # Table S15 (savings by period and season), Table S16 (by network)
    descriptor(D, 's9', 'against no storage, by planning period and season (k\\euro{} of total discounted planning cost, ', [0], 'discount-rate label 2%')
    a('S9.T15.R', 'Table S15 caption: R', 'individual cells are not separately resolved ($R = ', 0, 'R', occ=0)
    a('S9.T16.R', 'Table S16 caption: R', 'individual cells are not separately resolved ($R = ', 0, 'R', occ=1)
    descriptor(D, 's9', 'by network and planning period (k\\euro{}). The unit is connected at node~', [0], 'node label 5')
    tsec = D.find('s9', '\\label{tab:supp-savings-period-season}')
    tsec_end = D.text.index('\\end{table}', tsec)
    for block, pre in (('Avoided DN flexibility cost', 'dn'), ('Avoided TN generation cost', 'tn')):
        bstart = D.text.index(block, tsec)
        for per, yr in (('2025--2029', '2025'), ('2030--2034', '2030'), ('2035--2039', '2035'), ('Horizon', 'H')):
            p = D.text.index(per + ' & ', bstart)
            assert p < tsec_end
            toks = tokens2(D.text, p + len(per), D.text.index('\\\\', p))
            if yr != 'H':
                for t in tokens2(D.text, p, p + len(per)):
                    DESCRIPTORS.append({'doc': D.name, 'region': 's9', 'line': D.line_of(t['start']), 'token': t['raw'],
                                        'anchor': per, 'reason': 'period label'})
                    D.claimed.append((t['start'], t['end'], 'descriptor'))
            for j, day in enumerate(('Spring', 'Summer', 'Autumn', 'Winter', 'Total')):
                if yr == 'H':
                    rn = f'{pre}_n5' if day == 'Total' else f'{pre}_n5_H_{day}'
                else:
                    rn = f'{pre}_n5_{yr}' if day == 'Total' else f'{pre}_n5_{yr}_{day}'
                add(O, D, 's9', f'S9.T15.{pre}.{yr}.{day}', f'Table S15: {block}, {per}, {day}', toks[j], V(rn), S(rn), scale=K)
    tsec = D.find('s9', '\\label{tab:supp-savings-network}')
    for per, yr in (('2025--2029', '2025'), ('2030--2034', '2030'), ('2035--2039', '2035'), ('Horizon', 'H')):
        p = D.text.index(per + ' & ', tsec)
        toks = tokens2(D.text, p + len(per), D.text.index('\\\\', p))
        if yr != 'H':
            for t in tokens2(D.text, p, p + len(per)):
                DESCRIPTORS.append({'doc': D.name, 'region': 's9', 'line': D.line_of(t['start']), 'token': t['raw'],
                                    'anchor': per, 'reason': 'period label'})
                D.claimed.append((t['start'], t['end'], 'descriptor'))
        for j, node in enumerate(('5', '7', '9', 'Total')):
            if yr == 'H':
                rn = 'dn_n5' if node == 'Total' else f'dn_n5_H_node{node}'
            else:
                rn = f'dn_n5_{yr}' if node == 'Total' else f'dn_n5_{yr}_node{node}'
            add(O, D, 's9', f'S9.T16.{yr}.{node}', f'Table S16: {per}, node {node}', toks[j], V(rn), S(rn), scale=K)
    hdr = D.find('s9', 'Planning period & ADN node~')
    for t in tokens2(D.text, hdr, D.text.index('\\\\', hdr)):
        DESCRIPTORS.append({'doc': D.name, 'region': 's9', 'line': D.line_of(t['start']), 'token': t['raw'],
                            'anchor': 'Table S16 header', 'reason': 'node labels'})
        D.claimed.append((t['start'], t['end'], 'descriptor'))
    # resolved rule constants
    a('S9.rule.R3', 'S9 aging text: resolution rule R + 3 kEUR', 'is resolved when $|\\Delta| \\ge R + ', 0, 'BAND')
    descriptor(D, 's9', 'is resolved when $|\\Delta| \\ge R + 3$~k\\euro{}, $V \\le R/', [0], 'rule constant R/4 (acceptance threshold, definitional)')
    # Table S17 aging (selected plan)
    descriptor(D, 's9', 'Per-period values: ', [0, 1, 2, 3], 'period labels')
    descriptor(D, 's9', 'savings against no storage (k\\euro{} of total discounted planning cost, ', [0], 'discount-rate label 2%')
    cols = ('A', 'B', 'base')
    rowdefs = (('Operating savings & ', {'A': 'opsave_A', 'B': 'opsave_B', 'base': 'opsave_n5'}, K),
               ('\\quad Avoided DN flexibility cost & ', {'A': 'dn_A', 'B': 'dn_B', 'base': 'dn_n5'}, K),
               ('\\quad Avoided TN generation cost & ', {'A': 'tn_A', 'B': 'tn_B', 'base': 'tn_n5'}, K),
               ('Net saving without terminal credit & ', {'A': 'nsnc_A', 'B': 'nsnc_C', 'base': 'nsnc_n5'}, K),
               ('Terminal credit & ', {'A': 'TV_A', 'B': 'TV_B', 'base': 'TV_n5'}, K),
               ('Net saving with terminal credit & ', {'A': 'nswc_A', 'B': 'nswc_B', 'base': 'ns_n5'}, K),
               ('$V$ against no storage (\\euro{}) & ', {'A': 'V_A_x0', 'B': 'V_B_x0', 'base': 'V_base_x0'}, 1))
    for lab, km, sc in rowdefs:
        for j, c in enumerate(cols):
            t = D.token_after('s9', lab, j)
            add(O, D, 's9', f'S9.T17.{lab.strip(" &$")[:24]}.{c}', f'Table S17: {lab.strip(" &")} ({c})', t, V(km[c]), S(km[c]), scale=sc)
    for lab, pref, sc in (('Equivalent full cycles per day & ', 'efc', 1), ('SoH at the end of the period & ', 'soh', 1),
                          ('Available energy (MWh) & ', 'eav', 1)):
        j = 0
        for c in cols:
            for yr in ('2030', '2035'):
                t = D.token_after('s9', lab, j)
                add(O, D, 's9', f'S9.T17.{pref}.{c}.{yr}', f'Table S17: {pref} ({c}, {yr})', t, V(f'{pref}_{c}_{yr}'),
                    S(f'{pref}_{c}_{yr}'), scale=sc)
                j += 1
    # Table S17 E-number rows: the mapping of setting -> evaluation is checked in the S7 audit (E71-E73 identities)
    for lab in ('Evaluation (credit in the objective) & ', 'Evaluation without the credit & '):
        p = D.find('s9', lab) + len(lab)
        for t in tokens2(D.text, p, D.text.index('\\\\', p)):
            DESCRIPTORS.append({'doc': D.name, 'region': 's9', 'line': D.line_of(t['start']), 'token': t['raw'],
                                'anchor': lab, 'reason': 'E-number row reference (identity checked in S7 audit)'})
            D.claimed.append((t['start'], t['end'], 'descriptor'))
    # Table S18 pairs
    pairs = (('No aging $-$ Cycling aging only (E71, E72) & operating savings & ', 'opsave_A', 'opsave_B', 'V_A_B', 'op'),
             ('Cycling aging only $-$ Cycling and calendar aging (E72, E23) & operating savings & ', 'opsave_B', 'opsave_n5', 'V_B_base', 'op'),
             ('No aging $-$ Cycling and calendar aging (E71, E23) & operating savings & ', 'opsave_A', 'opsave_n5', 'V_A_base', 'op'),
             ('No aging $-$ Cycling aging only, re-optimized without the credit (E71, E73) & net saving without terminal credit & ', 'nsnc_A', 'nsnc_C', 'V_A_C_nc', 'nc'),
             ('Cycling aging only, re-optimized without the credit $-$ Cycling and calendar aging, re-optimized without the credit (E73, E54) & net saving without terminal credit & ', 'nsnc_C', 'nsnc_n5', 'V_C_notv_nc', 'nc'),
             ('Cycling aging only $-$ Cycling aging only, re-optimized without the credit (E72, E73) & operating savings & ', 'opsave_B', 'opsave_C', 'V_B_C', 'op'))
    for i, (lab, k1, k2, kv, kind) in enumerate(pairs):
        p0 = D.find('s9', lab)
        for t in tokens2(D.text, p0, p0 + len(lab)):
            DESCRIPTORS.append({'doc': D.name, 'region': 's9', 'line': D.line_of(t['start']), 'token': t['raw'],
                                'anchor': f'Table S18 row {i + 1}', 'reason': 'E-number row reference'})
            D.claimed.append((t['start'], t['end'], 'descriptor'))
        d = V(k1) - V(k2)
        t = D.token_after('s9', lab, 0)
        add(O, D, 's9', f'S9.T18.{i + 1}.d', f'Table S18 row {i + 1}: Delta (kEUR)', t, d, S(k1, k2), scale=K)
        p = t['end']
        cells = D.text[p:D.text.index('\\\\', p)]
        if kind == 'op':
            t2 = D.token_after('s9', lab, 1)
            add(O, D, 's9', f'S9.T18.{i + 1}.pct', f'Table S18 row {i + 1}: share of no-aging operating savings (%)', t2,
                d / V('opsave_A'), S(k1, k2, 'opsave_A'), scale=0.01)
            tv_ = D.token_after('s9', lab, 2)
        else:
            tv_ = D.token_after('s9', lab, 1)
        add(O, D, 's9', f'S9.T18.{i + 1}.V', f'Table S18 row {i + 1}: V (EUR)', tv_, V(kv), S(kv), scale=1,
            note='no-credit form (nu of I + Q)' if kind == 'nc' else 'credit form (nu of I + Q - C)')
        # class
        lp = D.text.index('\\\\', tv_['end'])
        cls_span = (D.text.rindex('&', tv_['end'], lp) + 1, lp)
        gates = True
        cls = resolved_class(d, V(kv), gates)
        add_string(O, D, 's9', f'S9.T18.{i + 1}.class', f'Table S18 row {i + 1}: class', cls_span, cls, S(kv),
                   'same plan, two settings: resolved iff |d| >= R + 3 kEUR, V <= R/4, limits met (all 5/5 here)')
    # Figure S21 caption
    a('S9.F21.min', 'S9 Fig (SoH) caption: minimum SoH', 'The dash-dotted line marks the minimum SoH of ', 0, 'min_soh', scale=1)
    for j, rn in enumerate(('soh_base_2035', 'soh_B_2035', 'soh_A_2035')):
        a(f'S9.F21.soh{j}', f'S9 Fig (SoH) caption: SoH end of second period ({rn})', 'At the end of the second planning period the SoH is ', j, rn, scale=1)
    for j, rn in enumerate(('nsnc_n5', 'nsnc_C', 'nsnc_A')):
        a(f'S9.F21.nc{j}', f'S9 Fig (SoH) caption: net saving w/o credit ({rn})', 'and the net saving without terminal credit is ', j, rn)
    # 0.75x section
    descriptor(D, 's9', '\\subsection*{Price level ', [0], 'price-level label 0.75x')
    descriptor(D, 's9', 'The paper reports the four fixed plans at ', [0], 'price-level label 0.75x')
    descriptor(D, 's9', 'Net saving of the four fixed plans at ', [0], 'price-level label 0.75x')
    for lab, rn, dref, plan in (('5--2030--1/4 (selected plan) & ', 'ns_n5_075', 'D46', 'n5'),
                                ('5--2030--1.25/4 & ', 'ns_n5p125_075', 'D76', 'n5p125'),
                                ('9--2030--1/4 & ', 'ns_n9_075', 'D77', 'n9'),
                                ('7--2025--0.25/1 (reference investment) & ', 'ns_n7_075', 'D75', 'n7')):
        p0 = D.find('s9', lab)
        for t in tokens2(D.text, p0, p0 + len(lab)):
            DESCRIPTORS.append({'doc': D.name, 'region': 's9', 'line': D.line_of(t['start']), 'token': t['raw'],
                                'anchor': lab, 'reason': 'plan descriptor node--year--MVA/MWh'})
            D.claimed.append((t['start'], t['end'], 'descriptor'))
        t = D.token_after('s9', lab, 0)
        add(O, D, 's9', f'S9.T19.{plan}', f'Table S19: {plan} net saving at 0.75x', t, V(rn), S(rn), scale=K)
        lp = D.text.index('\\\\', t['end'])
        cells = re.split(r'(?<!\\)&', D.text[t['end']:lp])
        # cells: ['$', ' worse ', ' D46 ']
        cs = t['end'] + len(cells[0]) + 1
        cls_span = (cs, cs + len(cells[1]))
        dF = -V(rn)
        add_string(O, D, 's9', f'S9.T19.{plan}.class', f'Table S19: {plan} class', cls_span,
                   'worse' if dF >= R_EUR + BAND_EUR else ('improvement' if dF <= -(R_EUR + BAND_EUR) else 'not significant'),
                   S(rn), 'worse iff dF >= R + 3 kEUR (V, A and limits checked in the S8 rows D46/D75-D77, carried)')
        rs = cs + len(cells[1]) + 1
        for t2 in tokens2(D.text, rs, lp):
            DESCRIPTORS.append({'doc': D.name, 'region': 's9', 'line': D.line_of(t2['start']), 'token': t2['raw'],
                                'anchor': lab, 'reason': f'S8 row reference {dref}'})
            D.claimed.append((t2['start'], t2['end'], 'descriptor'))


# ----------------------------------------------------------------------------------------------------------------
# S7 rows E67-E73
# ----------------------------------------------------------------------------------------------------------------
def audit_s7(D, R, V, S, rec):
    O = 'supplement S7 (E67-E73)'
    E = rec['E']
    rows = {'E67': ('n5_05', 'C\\&C'), 'E68': ('n5p125_05', 'C\\&C'), 'E69': ('n9_05', 'C\\&C'),
            'E70': ('n9_1x', 'C\\&C'), 'E71': ('pcA', 'None'), 'E72': ('pcB', 'Cyc'), 'E73': ('pcC', 'Cyc, no credit')}
    plans = {'n5_05': '5--2030--1/4 (selected plan)', 'n5p125_05': '5--2030--1.25/4', 'n9_05': '9--2030--1/4',
             'n9_1x': '9--2030--1/4', 'pcA': '5--2030--1/4 (selected plan)', 'pcB': '5--2030--1/4 (selected plan)',
             'pcC': '5--2030--1/4 (selected plan)'}
    for eid, (k, setting) in rows.items():
        e = E[k]
        cells = D.row_cells('s7', eid + '$^{\\dagger}$ & ')
        # plan and setting
        add_string(O, D, 's7', f'S7.{eid}.plan', f'{eid}: plan', cells[1], strip_tex(plans[k]), [e['er_src']],
                   'plan label of the evaluation record (candidate_canonical)')
        exp_setting = {'pcA': 'None', 'pcB': 'Cyc', 'pcC': 'Cyc, no credit'}.get(k, 'C&C')
        add_string(O, D, 's7', f'S7.{eid}.setting', f'{eid}: setting', cells[2], exp_setting, [e['er_src']],
                   'aging variant and TV flag of the evaluation record')
        F_ = e['F']
        for ci, (nm, val) in enumerate((('F', F_), ('I', e['I']), ('Q', e['gross']))):
            toks = tokens2(D.text, *cells[3 + ci])
            add(O, D, 's7', f'S7.{eid}.{nm}', f'{eid}: {nm} (kEUR)', toks[0], val, [e['cb_src']], scale=1e3,
                note='F = I + Q (no-credit evaluation)' if (k == 'pcC' and nm == 'F') else None)
        ctext = strip_tex(D.cell_text(cells[6]))
        if e['tv_in_objective'] is False:
            add_string(O, D, 's7', f'S7.{eid}.C', f'{eid}: C^Salvage', cells[6], 'n.o.', [e['er_src']],
                       'n.o. iff s56_terminal_value_in_objective is False')
        else:
            toks = tokens2(D.text, *cells[6])
            add(O, D, 's7', f'S7.{eid}.C', f'{eid}: C^Salvage (kEUR)', toks[0], e['TV'], [e['cb_src']], scale=1e3)
        # terms row
        tcells = D.row_cells('s7', eid + ' & ')
        add_string(O, D, 's7', f'S7.{eid}.plan2', f'{eid} (terms): plan', tcells[1], strip_tex(plans[k]), [e['er_src']], 'plan label')
        toks = tokens2(D.text, *tcells[2])
        add(O, D, 's7', f'S7.{eid}.kstar', f'{eid}: k*', toks[0], e['kstar'], [e['terms_src']], scale=1)
        toks = tokens2(D.text, *tcells[3])
        add(O, D, 's7', f'S7.{eid}.nu', f'{eid}: nu (EUR)', toks[0], e['nu'], [e['pc_src']], scale=1,
            note=(f'record S = {e["S_rec"]:.4f}; for the no-credit evaluation the range of I + Q is {e["nu_noTV"]:.1f} EUR '
                  '(the printed nu is the range of I + Q - C)' if k == 'pcC' else f'record S = {e["S_rec"]:.4f}'))
        for ci, nm in ((4, 'PR'), (5, 'A'), (6, 'G')):
            toks = tokens2(D.text, *tcells[ci])
            add(O, D, 's7', f'S7.{eid}.{nm}', f'{eid}: {nm} (EUR)', toks[0], e[nm], [e['terms_src']], scale=1)
        ng = sum(1 for v in e['gates'].values() if v)
        add_string(O, D, 's7', f'S7.{eid}.limits', f'{eid}: limits', tcells[7], f'{ng}/{len(e["gates"])}',
                   [e['terms_src']], 'count of gates true')
        # multiplier read-back (1x rows use 2.0)
        exp_mult = 1.0 if k.endswith('_05') else 2.0
        ITEMS.append({'id': f'S7.{eid}.mult', 'object': O, 'region': 's7', 'location': f'{eid}: price level (section heading)',
                      'line': D.line_of(cells[0][0]), 'text_value': '0.5x' if exp_mult == 1.0 else '1x',
                      'record_value': {'evaluation_record.flex_price_multiplier': e['flex_mult'],
                                       'cost_breakdown.flex_price_split_readback': e['flex_mult_cb']},
                      'sources': [e['er_src'], e['cb_src']], 'rounding_rule': 'paper level = record multiplier / 2',
                      'verdict': 'match' if (e['flex_mult'] == exp_mult and e['flex_mult_cb'] in (exp_mult, None)) else 'mismatch',
                      'note': None})


# ----------------------------------------------------------------------------------------------------------------
# S8 new rows
# ----------------------------------------------------------------------------------------------------------------
def audit_s8(D, R, V, S, rec):
    O = 'supplement S8 (new rows)'
    E = rec['E']
    with open(LOCMAP) as f:
        new_rows = [r['v8_no'] for r in csv.DictReader(f) if r['v7_no'] == 'new']
    READS[LOCMAP] = sha(LOCMAP)
    new_rows = sorted(set(new_rows), key=lambda s: int(s[1:]))
    G = lambda k: E[k]   # noqa: E731
    gates = lambda *ks: all(E[k]['gates_ok'] for k in ks)   # noqa: E731
    Asum = lambda *ks: sum(E[k]['A'] for k in ks)   # noqa: E731
    K = 1e3
    spec = {
        # id: (delta, scale, pct (value, scale) or None, V (value or None), class or None, sources)
        'D2': (-(V('opsave_A') - V('opsave_n5')), K, ((V('opsave_A') - V('opsave_n5')) / V('opsave_A'), 0.01), V('V_A_base'),
               resolved_class(V('opsave_A') - V('opsave_n5'), V('V_A_base'), gates('pcA', 'n5_1x')), S('opsave_A', 'opsave_n5', 'V_A_base')),
        'D3': (V('share_node79'), 0.01, None, None, '---', S('share_node79')),
        'D14': (V('TV_n5p125'), K, None, None, '---', S('TV_n5p125')),
        'D19': (V('ns_over_I'), 0.01, None, None, '---', S('ns_over_I')),
        'D21': (V('pair_n9_n5'), K, None, V('V_n9_n5'),
                report_class(V('pair_n9_n5'), V('V_n9_n5'), Asum('n9_1x', 'n5_1x'), gates('n9_1x', 'n5_1x')), S('pair_n9_n5', 'V_n9_n5')),
        'D22': (-V('ns_n9'), K, None, V('V_n9_x0'),
                report_class(-V('ns_n9'), V('V_n9_x0'), Asum('n9_1x', 'x0_1x'), gates('n9_1x', 'x0_1x')), S('ns_n9', 'V_n9_x0')),
        'D23': (-V('dn_n5_2030'), K, None, None, '---', S('dn_n5_2030')),
        'D24': (-V('dn_n5_2035'), K, None, None, '---', S('dn_n5_2035')),
        'D25': (-V('tn_n5_2030'), K, None, None, '---', S('tn_n5_2030')),
        'D26': (-V('tn_n5_2035'), K, None, None, '---', S('tn_n5_2035')),
        'D27': (V('share_node5'), 0.01, None, None, '---', S('share_node5')),
        'D28': (-V('opsave_B'), K, None, None, '---', S('opsave_B')),
        'D29': (-V('opsave_A'), K, None, None, '---', S('opsave_A')),
        'D31': (-V('dn_B'), K, None, None, '---', S('dn_B')),
        'D32': (-V('dn_A'), K, None, None, '---', S('dn_A')),
        'D34': (-V('tn_B'), K, None, None, '---', S('tn_B')),
        'D35': (-V('tn_A'), K, None, None, '---', S('tn_A')),
        'D36': (-V('nsnc_C'), K, None, V('V_C_x0'),
                report_class(-V('nsnc_C'), V('V_C_x0'), Asum('pcC', 'x0_1x'), gates('pcC', 'x0_1x')), S('nsnc_C', 'V_C_x0')),
        'D37': (-V('nsnc_A'), K, None, V('V_A_x0'),
                report_class(-V('nsnc_A'), V('V_A_x0'), Asum('pcA', 'x0_1x'), gates('pcA', 'x0_1x')), S('nsnc_A', 'V_A_x0')),
        'D38': (V('TV_B'), K, None, None, '---', S('TV_B')),
        'D39': (V('TV_A'), K, None, None, '---', S('TV_A')),
        'D40': (-V('nswc_B'), K, None, V('V_B_x0'),
                report_class(-V('nswc_B'), V('V_B_x0'), Asum('pcB', 'x0_1x'), gates('pcB', 'x0_1x')), S('nswc_B', 'V_B_x0')),
        'D41': (-V('nswc_A'), K, None, V('V_A_x0'),
                report_class(-V('nswc_A'), V('V_A_x0'), Asum('pcA', 'x0_1x'), gates('pcA', 'x0_1x')), S('nswc_A', 'V_A_x0')),
        'D42': (-(V('opsave_A') - V('opsave_B')), K, ((V('opsave_A') - V('opsave_B')) / V('opsave_A'), 0.01), V('V_A_B'),
                resolved_class(V('opsave_A') - V('opsave_B'), V('V_A_B'), gates('pcA', 'pcB')), S('opsave_A', 'opsave_B', 'V_A_B')),
        'D43': (-(V('opsave_B') - V('opsave_n5')), K, ((V('opsave_B') - V('opsave_n5')) / V('opsave_A'), 0.01), V('V_B_base'),
                resolved_class(V('opsave_B') - V('opsave_n5'), V('V_B_base'), gates('pcB', 'n5_1x')), S('opsave_B', 'opsave_n5', 'V_B_base')),
        'D45': (-V('ns_n5_05'), K, None, V('V_n5_x0_05'),
                report_class(-V('ns_n5_05'), V('V_n5_x0_05'), Asum('n5_05', 'x0_05'), gates('n5_05', 'x0_05')), S('ns_n5_05', 'V_n5_x0_05')),
        'D72': (-V('ns_n5p125_05'), K, None, V('V_n5p125_x0_05'),
                report_class(-V('ns_n5p125_05'), V('V_n5p125_x0_05'), Asum('n5p125_05', 'x0_05'), gates('n5p125_05', 'x0_05')),
                S('ns_n5p125_05', 'V_n5p125_x0_05')),
        'D73': (-V('ns_n9_05'), K, None, V('V_n9_x0_05'),
                report_class(-V('ns_n9_05'), V('V_n9_x0_05'), Asum('n9_05', 'x0_05'), gates('n9_05', 'x0_05')), S('ns_n9_05', 'V_n9_x0_05')),
    }
    missing = [r for r in new_rows if r not in spec]
    if missing:
        raise KeyError(f'S8 new rows without a recomputation: {missing}')
    for rid in new_rows:
        dval, sc, pct, vv, cls, srcs = spec[rid]
        cells = D.row_cells('s8', rid + ' & ')
        toks = tokens2(D.text, *cells[2])
        is_pct = (sc == 0.01)
        add(O, D, 's8', f'S8.{rid}.delta', f'{rid}: Delta' + (' (%)' if is_pct else ' (kEUR)'), toks[0], dval, srcs,
            scale=sc)
        if pct is not None:
            add(O, D, 's8', f'S8.{rid}.pct', f'{rid}: Delta as % of no-aging operating savings', toks[1], pct[0], srcs,
                scale=pct[1])
        vt = tokens2(D.text, *cells[3])
        if vv is None:
            add_string(O, D, 's8', f'S8.{rid}.V', f'{rid}: V', cells[3], '---', srcs, 'no V for components/shares')
        else:
            add(O, D, 's8', f'S8.{rid}.V', f'{rid}: V (EUR)', vt[0], vv, srcs, scale=1,
                note='credit (map) form: nu of I + Q - C' + ('; the no-credit form of this pair is '
                     f'{vpair(E["pcC"], E["x0_1x"], True):.1f}' if rid == 'D36' else ''))
        add_string(O, D, 's8', f'S8.{rid}.class', f'{rid}: class', cells[4], cls, srcs,
                   'report class (paper) / resolved (same plan, two settings); see rules')


# ----------------------------------------------------------------------------------------------------------------
# (d) Figure S2 data
# ----------------------------------------------------------------------------------------------------------------
def audit_fig_s2(rec):
    import zipfile
    out = {'object': 'supplement Fig. S2 data', 'checks': []}
    z8, z7 = zipfile.ZipFile(V8ZIP), zipfile.ZipFile(V7ZIP)
    READS[V8ZIP], READS[V7ZIP] = sha(V8ZIP), sha(V7ZIP)
    r8 = list(csv.DictReader(io.StringIO(z8.read('S1_market_scenarios.csv').decode())))
    r7 = list(csv.DictReader(io.StringIO(z7.read('S1_market_scenarios.csv').decode())))
    key = lambda r: (r['year'], r['season'], r['price'], r['profile'])   # noqa: E731
    m7 = {key(r): r for r in r7}
    hrs = [f'h{h:02d}' for h in range(24)]
    stats = {}
    for r in r8:
        k = key(r)
        o = m7.get(k)
        grp = ('2025' if r['year'] == '2025' else 'other', r['price'])
        st = stats.setdefault(grp, {'rows': 0, 'cells': 0, 'exact': 0, 'max_rel': 0.0, 'missing_in_v7': 0,
                                    'price_level': set(), 'probability_equal': 0})
        st['rows'] += 1
        if o is None:
            st['missing_in_v7'] += 1
            continue
        st['price_level'].add(r.get('price_level'))
        st['probability_equal'] += int(r['probability'] == o['probability'])
        f = 2.0 if r['price'] == 'flexibility' else 1.0
        for h in hrs:
            a, b = float(r[h]), f * float(o[h])
            st['cells'] += 1
            st['exact'] += int(a == b)
            st['max_rel'] = max(st['max_rel'], abs(a - b) / max(abs(b), 1e-300))
    for k, st in stats.items():
        st['price_level'] = sorted(x for x in st['price_level'] if x is not None)
    for (yr, price), st in sorted(stats.items()):
        exp = '2 x v7' if price == 'flexibility' else '= v7'
        ok = st['missing_in_v7'] == 0 and st['exact'] == st['cells'] and st['probability_equal'] == st['rows'] - st['missing_in_v7']
        out['checks'].append({'id': f'S2data.{yr}.{price}', 'location': f'S1_market_scenarios.csv, year {yr}, {price} rows',
                              'text_value': f'v8 draft zip values ({st["rows"]} rows, {st["cells"]} hourly cells)',
                              'record_value': f'{exp} (v7 zip); exact equal {st["exact"]}/{st["cells"]}; max rel dev '
                                              f'{st["max_rel"]:.3g}; price_level {st["price_level"]}',
                              'verdict': 'match' if ok else 'mismatch',
                              'sources': [src(V8ZIP, 'S1_market_scenarios.csv'), src(V7ZIP, 'S1_market_scenarios.csv')]})
    # expected value of the Expert check: 2025 Spring h00 expected profile 48.90 EUR/MWh at 0.5x -> 97.80 at 1x
    exp_rows = [r for r in r8 if r['year'] == '2025' and r['season'] == 'Spring' and r['price'] == 'flexibility'
                and 'expected' in r['profile']]
    if exp_rows:
        v = float(exp_rows[0]['h00'])
        out['checks'].append({'id': 'S2data.spring_h00', 'location': 'S1_market_scenarios.csv 2025 Spring flexibility expected h00',
                              'text_value': repr(v), 'record_value': '97.80 (2 x 48.90, TASKS Expert check)',
                              'verdict': 'match' if f'{v:.2f}' == '97.80' else 'mismatch', 'sources': [src(V8ZIP, 'S1_market_scenarios.csv')]})
    # the multiplier the 1x records used
    E = rec['E']
    ones = [k for k in E if k.endswith('_1x') or k in ('pcA', 'pcB', 'pcC', 'sp_x0', 'sp_n5', 'sp_n7')]
    vals = {k: (E[k]['flex_mult'], E[k]['flex_mult_cb']) for k in ones}
    ok = all(a == 2.0 and b in (2.0, None) for a, b in vals.values())
    out['checks'].append({'id': 'S2data.mult_1x', 'location': 'records of the base level (1x) used in this audit',
                          'text_value': 'base level 1x = data profiles x 2', 'record_value': vals,
                          'verdict': 'match' if ok else 'mismatch',
                          'sources': [E[k]['er_src'] for k in ones]})
    # the S1 text statement and Fig. S2 caption
    s1 = open(os.path.join(DRAFT, 's1.tex')).read()
    has = ('multiplied by 2' in s1) and ('base level (1$\\times$)' in s1)
    out['checks'].append({'id': 'S2data.s1_text', 'location': 's1.tex text and Fig. S2 caption',
                          'text_value': 'the base prices are these profiles multiplied by 2; caption "at the base level (1x)"',
                          'record_value': 'multiplier 2.0 (records above)', 'verdict': 'match' if has else 'mismatch',
                          'sources': [src(os.path.join(DRAFT, 's1.tex'), 'text')]})
    return out


# ----------------------------------------------------------------------------------------------------------------
# (e) carried S7 / S8 numbers equal to v7 (sample of 20, fixed seed) + full diff for information
# ----------------------------------------------------------------------------------------------------------------
def audit_carried(draft_dir):
    out = {'object': 'supplement carried S7/S8 numbers vs v7', 'seed': SEED, 'checks': [], 'full_diff': []}
    d8 = {p: open(os.path.join(draft_dir, f'{p}.tex')).read() for p in ('s7', 's8')}
    d7 = {p: open(os.path.join(V7DIR, f'{p}.tex')).read() for p in ('s7', 's8')}
    for p in ('s7', 's8'):
        READS[os.path.join(V7DIR, f'{p}.tex')] = sha(os.path.join(V7DIR, f'{p}.tex'))

    def rows(text, prefix_re):
        res = {}
        for m in re.finditer(r'(?m)^(' + prefix_re + r')((?:\$\^\{\\dagger\}\$)?) & (.*?)\\\\\s*$', text):
            rid = m.group(1)
            cells = [c.strip() for c in re.split(r'(?<!\\)&', m.group(3))]
            res.setdefault(rid, []).append(cells)
        return res
    s7v8, s7v7 = rows(d8['s7'], r'E\d+'), rows(d7['s7'], r'E\d+')
    s8v8, s8v7 = rows(d8['s8'], r'D\d+'), rows(d7['s8'], r'D\d+')
    with open(LOCMAP) as f:
        mp = {r['v8_no']: r['v7_no'] for r in csv.DictReader(f)}
    pop = []
    for rid, lst8 in s7v8.items():
        if int(rid[1:]) > 66 or rid not in s7v7:
            continue
        for ti, c8 in enumerate(lst8):
            c7 = s7v7[rid][ti] if ti < len(s7v7[rid]) else None
            for ci in range(1, len(c8)):
                v7c = None if c7 is None or ci >= len(c7) else c7[ci]
                if re.search(r'\d', c8[ci]) or (v7c is not None and re.search(r'\d', v7c)):
                    pop.append(('s7', rid, ti, ci, c8[ci], v7c, f'S7 {rid} table {ti + 1} column {ci + 2}'))
    for rid, lst8 in s8v8.items():
        v7id = mp.get(rid)
        if not v7id or v7id == 'new' or v7id not in s8v7:
            continue
        c8, c7 = lst8[0], s8v7[v7id][0]
        for ci in (1, 2):   # Delta, V or terms
            pop.append(('s8', rid, 0, ci, c8[ci], c7[ci] if ci < len(c7) else None, f'S8 {rid} (v7 {v7id}) column {ci + 2}'))
        if len(c8) > 3 and (len(c7) <= 3 or c8[3] != c7[3]):
            out['full_diff'].append({'location': f'S8 {rid} (v7 {v7id}) class column', 'v8': c8[3],
                                     'v7': c7[3] if len(c7) > 3 else None})
    for p_, rid, ti, ci, a, b, loc in pop:
        if a != b:
            out['full_diff'].append({'location': loc, 'v8': a, 'v7': b})
    rng = random.Random(SEED)
    sample = rng.sample(pop, 20)
    for p_, rid, ti, ci, a, b, loc in sample:
        out['checks'].append({'id': f'carried.{p_}.{rid}.{ti}.{ci}', 'location': loc, 'text_value': a,
                              'record_value': b, 'verdict': 'match' if a == b else 'mismatch',
                              'sources': [src(os.path.join(V7DIR, f'{p_}.tex'), f'row {rid}')]})
    out['population_size'] = len(pop)
    out['sampling'] = f'random.Random({SEED}).sample(population, 20); population = numeric cells of carried S7 rows ' \
                      f'E1-E66 (both tables, columns 3+) and Delta / V cells of carried S8 rows (v7 number by the ' \
                      f'location-change map)'
    return out


if __name__ == '__main__':
    main()
