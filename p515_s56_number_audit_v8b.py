#!/usr/bin/env python
"""P5.15 S56 W-v8d -- independent number audit, parameterised (v8b of p515_s56_number_audit_v8.py, b55d2c51).

ZERO SOLVES. SolveProfileGuard(permitted=()) is installed before any other project import and verified at exit
(verify(0)); pickle.load / loads / Unpickler are blocked for the whole run. No production module is imported.

What changed against p515_s56_number_audit_v8.py (b55d2c51; that script and its outputs are kept unchanged):
  * parameters: --manuscript-commit (read with `git show <c>:main.tex` from the read-only clone), --supplement-dir,
    --supplement-zip (default: the single SRP1_supplement_v8*.zip of the dir), --locmap, --run-kind, --out;
  * --b55d2c51 reproduces the b55d2c51 audit exactly (its scope, the no-credit form of V on the two no-credit S9 pairs,
    the draft-1 S1 text check, its positive control); --reproduce-check <audit.json> compares every audit field;
  * anchors are phrases with alternatives (one per wording audited; At(phrase, k) where the order of the values
    differs); a missing anchor, token or table row is an item with verdict 'anchor-missing', never skipped;
  * extended scope (default): Appendix C text outside its tables (and its tables, as before), every numeric token in
    the Abstract, Highlights, Section 4, Conclusions and Appendix C claimed or listed with a reason;
  * class words: where the paper attaches improvement / worse / (not) significant / indistinguishable / unresolved /
    resolved to a comparison, the word is checked against the record class under the paper's rules (rules.class_words);
    every class word in scope is checked or listed with a reason; a fixed self-test runs the known case each run;
  * supplement from draft 2 on: S1 text at the base level without the x2 clause, S1_market_base_profiles.csv
    flexibility rows = record multiplier (2.0) x the case-file values (energy rows = case file), the credit form of V
    on the two no-credit S9 pairs (Planner ruling on W-v8b), the S8 row set equal to the location map;
  * positive controls (extended): planted numeric change in main.tex and in s9.tex, planted class-word change,
    deleted anchor, moved anchor -- each compared with the run item by item.
W-v8f (Planner rulings on the dry run 6b5afa2f), extended scope only (--b55d2c51 unchanged): MS.4.5.gb ("about 15 GB")
  in binary units, GiB = 2^30 B, the unit of the paper's "32 GB" (record sp_rss_gib_mean); --locmap may be the
  build's v7 -> v8 map s12_location_map_v7_to_v8.csv, whose dropped v7 rows (no v8 number) are not S8 rows.
W-v8g (final commit b5e6550), extended scope only (--b55d2c51 unchanged): class-word anchors with the b5e6550 wording
  (l. 1371 "leave the preferred converter rating and location", l. 1572 / l. 1628 "The preferred converter rating and
  location"); "undetermined" recorded as 'no class word (undetermined)' when every attached comparison is not
  significant (rules.class_words); the machine memory "32" also against the launch records (MS.4.5.mem_l); the unit
  written after the two memory tokens and "about 15" recorded and checked (unit_check: one unit, GiB or GB).

Independence. The audit does NOT read the supplement's verifier (manuscript_review/verify_supplement.py), its writers
(supp6_*.py, gen_supplement.py) or the supplement record JSON. Every audited value is recomputed here from the primary
records (evaluation directories, evaluation-level records, frozen derived records read at their source keys, the
accounting / figure records, the case files and definitions.py). Text values are read from the .tex files themselves.

Rounding rule (every rounded item). The record value is scaled to the unit of the text and rounded with
Decimal(repr(x)).quantize(10^-nd, ROUND_HALF_UP), nd = the number of decimals written in the text. Verdicts:
  match / mismatch / boundary (within 1 % of a unit of the last written digit from a rounding midpoint: flagged,
  never passed) / no-source / anchor-missing / class-word mismatch.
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

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 W-v8b/W-v8d number audit (never solves)').install()
PICKLE_COUNTS = {'load': 0, 'loads': 0, 'Unpickler': 0}


def _blocked(kind):
    def f(*_a, **_k):
        PICKLE_COUNTS[kind] += 1
        raise RuntimeError(f'W-v8b: pickle.{kind} called -- no pickle loads are permitted')
    return f


pickle.load, pickle.loads, pickle.Unpickler = _blocked('load'), _blocked('loads'), _blocked('Unpickler')

P56 = 'data/SRP1/Results/P515S56'
CLONE = 'manuscript/6a67305f25e8348fb71380c3'
MS_COMMIT = '0094530'                                               # b55d2c51 defaults (reproduction)
DRAFT = 'manuscript_review/supplement_v8_draft_0094530'
V7DIR = 'manuscript_review/supplement_v7'
V8ZIP = f'{DRAFT}/SRP1_supplement_v8_draft_c05ebdab.zip'
V7ZIP = f'{V7DIR}/SRP1_supplement_v7_5982b57c.zip'
LOCMAP = 'manuscript_review/supplement_v8_evidence/s12_location_changes.csv'
SEED = 20261212
MARKET_XLSX = 'data/SRP1/MarketData/SRP1_market_data.xlsx'          # case file of the market base profiles
# run configuration (set from the command line in main(); the defaults are the b55d2c51 run)
CFG = {'ms_commit': MS_COMMIT, 'ms_tex': None, 'supp_dir': DRAFT, 'supp_zip': V8ZIP, 'locmap': LOCMAP,
       'scope': 'b55d2c51', 'nc_pair_v_form': 'no-credit', 'run_kind': 'reproduction', 'label': ''}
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


class At(str):
    """an anchor alternative that carries its own token index (the wording of one version orders the values
    differently from another): At('The corresponding net savings with credit are ', 1)"""
    def __new__(cls, phrase, k):
        o = str.__new__(cls, phrase)
        o.k = k
        return o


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

    def find_alt(self, rid, anchor, occ=0):
        """Locate an anchor phrase in a region. `anchor` is one phrase or a tuple of alternative phrases (the wording
        at each manuscript / supplement version audited); the first alternative that satisfies `occ` is used.
        Returns (position, the phrase used). No alternative found -> KeyError (reported as 'anchor-missing')."""
        s, e = self.regions[rid]
        alts = anchor if isinstance(anchor, (tuple, list)) else (anchor,)
        why = []
        for alt in alts:
            hits = [m.start() for m in re.finditer(re.escape(alt), self.text[s:e])]
            if occ == 'unique':
                if len(hits) == 1:
                    return s + hits[0], alt
                why.append(f'{alt!r} occurs {len(hits)} times')
            else:
                if len(hits) > occ:
                    return s + hits[occ], alt
                why.append(f'{alt!r} occurrence {occ} not found ({len(hits)} hits)')
        raise KeyError(f'{self.name}:{rid}: anchor missing: ' + '; '.join(why))

    def find(self, rid, anchor, occ=0):
        return self.find_alt(rid, anchor, occ)[0]

    def token_after(self, rid, anchor, k=0, occ='unique'):
        p0, used = self.find_alt(rid, anchor, occ)
        p = p0 + len(used)
        if isinstance(used, At):
            k = used.k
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


def unit_check(doc, iids, accepted):
    """W-v8g: the unit written right after the audited token of each item (e.g. '15~GiB'): recorded on the item
    (unit_written); every item must carry one unit, the same for all, from `accepted` (the paper's 'GB' was ruled the
    binary unit, W-v8d ruling (a)); otherwise each item's verdict becomes 'mismatch' with the reason in its note."""
    its = [i for i in ITEMS if i['id'] in iids and i['verdict'] != 'anchor-missing']
    units = {}
    for it in its:
        ends = [b for (_a, b, i) in doc.claimed if i == it['id']]
        m = re.match(r'(?:~|\\,|\s)*([A-Za-z]+)', doc.text[ends[-1]:ends[-1] + 16]) if ends else None
        units[it['id']] = m.group(1) if m else None
    ok = len(its) == len(iids) and len(set(units.values())) == 1 and next(iter(units.values())) in accepted
    for it in its:
        it['unit_written'] = units[it['id']]
        it['unit_rule'] = f'unit after the token: one of {list(accepted)}, the same for {list(iids)}'
        if not ok and it['verdict'] in ('match', 'boundary'):
            it['verdict'] = 'mismatch'
            it['note'] = (it.get('note') or '') + f'; unit check failed: units written {units}'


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
    alts = anchor if isinstance(anchor, (tuple, list)) else (anchor,)
    hits, used = [], None
    for alt in alts:
        if occ == 'unique':
            hits = [s + m.start() for m in re.finditer(re.escape(alt), doc.text[s:e])]
        else:
            try:
                hits = [doc.find(rid, alt, occ)]
            except KeyError:
                hits = []
        if hits:
            used = alt
            break
    if not hits and k_list:
        DESCRIPTOR_MISSES.append({'doc': doc.name, 'region': rid, 'anchor': anchor, 'reason': reason})
    for h in hits:
        toks = tokens2(doc.text, h + len(used), e)
        for k in k_list:
            t = toks[k]
            DESCRIPTORS.append({'doc': doc.name, 'region': rid, 'line': doc.line_of(t['start']), 'token': t['raw'],
                                'anchor': str(used), 'reason': reason})
            doc.claimed.append((t['start'], t['end'], 'descriptor'))


DESCRIPTORS = []
DESCRIPTOR_MISSES = []
ANCHOR_ERRORS = []
ITEM_META = {}       # id -> anchor phrase used, its sentence (positive controls; not part of the b55d2c51 items)
CLASS_CLAIMED = []   # (doc, start, end, id) of class words checked against the record class
CLASS_LISTED = []    # class words in scope that do not classify a comparison (definitions, rule statements), listed
CLASS_SELF_TEST = {}  # the known case (31667b4 l. ~1465) run through the checker as a fixed text, every run


def sentence_of(text, pos):
    a = max(text.rfind('. ', 0, pos) + 2, text.rfind('\n', 0, pos) + 1)
    while text[a] == ' ':
        a += 1
    m = re.compile(r'\.(?=\s|$)').search(text, pos)
    return text[a:m.end()] if m else text[a:pos]


def meta(iid, doc, rid, anchor, occ='unique'):
    p, used = doc.find_alt(rid, anchor, occ)
    ITEM_META[iid] = {'doc': doc.name, 'anchor_used': used, 'sentence': sentence_of(doc.text, p)}


ANCHOR_EXC = (KeyError, IndexError, ValueError, AttributeError)


def anchor_missing(obj, doc, rid, iid, location, anchor, ex):
    """An audited value whose anchor (or the numeric token after it, or its table row) is not found: never skipped,
    reported as an item with verdict 'anchor-missing' (and in coverage.anchor_errors)."""
    ANCHOR_ERRORS.append({'object': obj, 'id': iid, 'location': location, 'anchor': anchor, 'error': repr(ex)})
    ITEMS.append({'id': iid, 'object': obj, 'region': rid, 'location': location, 'line': None, 'text_value': None,
                  'record_value': None, 'sources': [], 'rounding_rule': 'n/a', 'verdict': 'anchor-missing',
                  'anchor': anchor if isinstance(anchor, str) else list(anchor) if anchor is not None else None,
                  'note': f'{doc.name if doc is not None else ""}: {ex}'})


def safe(fn, obj=None, doc=None, pos=None):
    """pos = (rid index or None, iid index, location index, anchor index) in the positional arguments of fn; with
    pos given an anchor failure becomes an 'anchor-missing' item, otherwise it is listed in coverage.anchor_errors"""
    def w(*a, **k):
        try:
            return fn(*a, **k)
        except ANCHOR_EXC as ex:
            if pos is not None:
                ri, ii, li, ai = pos
                anchor_missing(obj, doc, a[ri] if ri is not None else (k.get('rid') or ''), a[ii], a[li],
                               a[ai] if len(a) > ai else k.get('anchor'), ex)
            else:
                ANCHOR_ERRORS.append({'call': fn.__name__, 'args': [str(x)[:80] for x in a[:4]], 'error': repr(ex)})
            return None
    w.__name__ = fn.__name__
    return w


class anchor_block:
    """context manager for a group of supplement-table items that share one anchor (a row, a table label): an anchor
    failure inside the block becomes one 'anchor-missing' item for the block"""
    def __init__(self, obj, doc, rid, iid, location, anchor=None):
        self.args = (obj, doc, rid, iid, location, anchor)

    def __enter__(self):
        return self

    def __exit__(self, et, ev_, tb):
        if et is not None and issubclass(et, ANCHOR_EXC + (AssertionError,)):
            anchor_missing(*self.args, ev_)
            return True
        return False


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
def resolve_zip(supp_dir):
    zs = sorted(f for f in os.listdir(supp_dir) if re.fullmatch(r'SRP1_supplement_v8.*\.zip', f))
    if len(zs) != 1:
        raise SystemExit(f'--supplement-zip not given and {supp_dir} holds {len(zs)} SRP1_supplement_v8*.zip files: {zs}')
    return os.path.join(supp_dir, zs[0])


def inner_args(cfg, **over):
    c = dict(cfg, **over)
    a = ['--inner', '--no-positive-control', '--manuscript-commit', c['ms_commit'], '--supplement-dir', c['supp_dir'],
         '--supplement-zip', c['supp_zip'], '--locmap', c['locmap'], '--run-kind', c['run_kind']]
    if c.get('ms_tex'):
        a += ['--manuscript-tex', c['ms_tex']]
    if c['scope'] == 'b55d2c51':
        a += ['--b55d2c51']
    return a


def summary_for_compare(result):
    return {'counts': result['counts'],
            'items': [{k: i.get(k) for k in ('id', 'object', 'location', 'line', 'text_value', 'record_rounded',
                                             'verdict')} for i in result['items']],
            'non_match': [{k: i.get(k) for k in ('id', 'location', 'text_value', 'record_rounded', 'verdict')}
                          for i in result['items'] if i['verdict'] != 'match'],
            'unclaimed': [{k: u[k] for k in ('doc', 'region', 'line', 'token')} for u in result['coverage']['unclaimed']],
            'class_words_unclaimed': [{k: u[k] for k in ('doc', 'region', 'line', 'word')}
                                      for u in result['coverage'].get('class_words_unclaimed', [])],
            'descriptor_anchor_misses': result['coverage']['descriptor_anchor_misses']}


def main():
    ap = argparse.ArgumentParser(description='P5.15 S56 independent number audit (v8b: parameterised; Appendix C text; '
                                             'class words). Zero solves.')
    ap.add_argument('--out', default=None, help='output directory (new; never an existing cited artifact)')
    ap.add_argument('--manuscript-commit', default=MS_COMMIT, help='Overleaf commit read with git show <c>:main.tex '
                                                                    'from the read-only clone')
    ap.add_argument('--manuscript-tex', default=None, help='path of a main.tex copy (positive controls only)')
    ap.add_argument('--supplement-dir', '--draft-dir', dest='supp_dir', default=DRAFT)
    ap.add_argument('--supplement-zip', default=None, help='default: the single SRP1_supplement_v8*.zip of the dir')
    ap.add_argument('--locmap', default=LOCMAP, help='s12_location_changes.csv of the supplement build (new S8 rows)')
    ap.add_argument('--b55d2c51', action='store_true', help='the scope and conventions of the b55d2c51 audit '
                    '(no Appendix C text, no class words, V of no-credit S9 pairs in the no-credit form, the draft-1 '
                    'S1 text check); reproduces number_audit_v8_draft/audit.json')
    ap.add_argument('--run-kind', choices=('reproduction', 'provisional-dry-run', 'final'), default=None)
    ap.add_argument('--reproduce-check', default=None, help='committed audit.json to compare with (reproduction)')
    ap.add_argument('--no-positive-control', action='store_true')
    ap.add_argument('--inner', action='store_true', help=argparse.SUPPRESS)
    args = ap.parse_args()
    legacy = args.b55d2c51
    CFG.update({'ms_commit': args.manuscript_commit, 'ms_tex': args.manuscript_tex, 'supp_dir': args.supp_dir,
                'supp_zip': args.supplement_zip or resolve_zip(args.supp_dir), 'locmap': args.locmap,
                'scope': 'b55d2c51' if legacy else 'extended',
                'nc_pair_v_form': 'no-credit' if legacy else 'credit',
                'run_kind': args.run_kind or ('reproduction' if legacy else None)})
    if CFG['run_kind'] is None:
        raise SystemExit('--run-kind is required (provisional-dry-run or final) outside --b55d2c51')
    CFG['label'] = {'reproduction': f'reproduction of the b55d2c51 audit (manuscript {CFG["ms_commit"]})',
                    'provisional-dry-run': f'PROVISIONAL DRY RUN -- NOT THE FINAL AUDIT (manuscript at Overleaf '
                                           f'{CFG["ms_commit"]}, supplement {CFG["supp_dir"]})',
                    'final': f'final audit (manuscript at Overleaf {CFG["ms_commit"]}, supplement {CFG["supp_dir"]})'
                    }[CFG['run_kind']]
    if not args.inner and not args.out:
        raise SystemExit('--out is required')
    started = datetime.now(timezone.utc).isoformat()
    if not args.inner and CFG['run_kind'] == 'provisional-dry-run':
        print(CFG['label'], file=sys.stderr)
    result = run_audit(CFG['supp_dir'], CFG['ms_tex'])
    if args.inner:
        print(json.dumps(summary_for_compare(result), default=str))
        fails = GUARD.verify(0)
        sys.exit(1 if fails else 0)
    if args.no_positive_control:
        pc = None
    elif legacy:
        pc = positive_control_b55d2c51()
    else:
        pc = positive_controls(result)
    fails = GUARD.verify(0)
    result.update({
        'run_kind': CFG['run_kind'], 'run_label': CFG['label'],
        'config': {k: v for k, v in CFG.items()},
        'schema': 'p515_s56_number_audit_v8_v1' if legacy else 'p515_s56_number_audit_v8b_v1',
        'script': os.path.basename(__file__), 'script_sha256': sha(__file__),
        'command': [os.path.basename(sys.executable)] + sys.argv,
        'git_head': subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip(),
        'interpreter': sys.executable, 'started_utc': started, 'finished_utc': datetime.now(timezone.utc).isoformat(),
        'positive_control': pc, 'guard': {'counts': GUARD.counts, 'verify_0': fails}, 'pickle_counts': PICKLE_COUNTS,
        'solve_claim': 'zero solves: SolveProfileGuard(permitted=()) installed before any other project import, '
                       'verify(0) at exit; pickle load/loads/Unpickler blocked; no production module imported',
        'reads': {p: READS[p] for p in sorted(READS)},
    })
    if args.reproduce_check:
        result['reproduction_check'] = reproduction_check(result, args.reproduce_check)
    os.makedirs(args.out, exist_ok=True)
    with open(f'{args.out}/audit.json', 'w') as f:
        json.dump(result, f, indent=1, default=str)
    with open(f'{args.out}/audit.csv', 'w', newline='') as f:
        if CFG['run_kind'] != 'reproduction':
            f.write(f'# {CFG["label"]}\n')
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
    cov = result['coverage']
    out = {'run_label': CFG['label'], 'counts': result['counts'], 'coverage_unclaimed': len(cov['unclaimed']),
           'anchor_errors': len(cov['anchor_errors']), 'descriptor_anchor_misses': len(cov['descriptor_anchor_misses']),
           'positive_control_ok': (pc or {}).get('ok'), 'guard_verify_0': fails}
    if not legacy:
        out['class_words_unclaimed'] = len(cov['class_words_unclaimed'])
        out['class_word_self_test_ok'] = all(v['ok'] for v in result['class_word_self_test'].values())
    if args.reproduce_check:
        out['reproduction_ok'] = result['reproduction_check']['ok']
    print(json.dumps(out, indent=1))
    bad = fails or (pc is not None and not pc.get('ok')) or cov['unclaimed'] or cov['anchor_errors']
    if not legacy:
        bad = bad or cov['descriptor_anchor_misses'] or cov['class_words_unclaimed'] or \
            not all(v['ok'] for v in result['class_word_self_test'].values())
    if args.reproduce_check and not result['reproduction_check']['ok']:
        bad = True
    if bad:
        sys.exit(1)


# ----------------------------------------------------------------------------------------------------------------
REPRO_RUN_KEYS = {'schema', 'script', 'script_sha256', 'git_head', 'interpreter', 'started_utc', 'finished_utc',
                  'positive_control', 'guard', 'pickle_counts', 'solve_claim', 'run_kind', 'run_label', 'config',
                  'command', 'reproduction_check'}


def reproduction_check(result, ref_path):
    """Every audit field of the committed audit.json equals this run's: items (every field of every item, in order),
    counts, coverage, Figure S2 data check, carried sample, records summary, texts, rules and the files read with
    their sha256; and the positive control caught the same values. Run metadata (script name and hash, git head,
    times, interpreter) is listed, not compared."""
    ref = json.load(open(ref_path))
    READS_ref = sha(ref_path)
    cmp_keys = [k for k in ref if k not in REPRO_RUN_KEYS]
    mine = json.loads(json.dumps({k: result.get(k) for k in cmp_keys}, default=str))
    diffs = []
    for k in cmp_keys:
        if mine.get(k) != ref.get(k):
            if k == 'items':
                a, b = mine[k], ref[k]
                if len(a) != len(b):
                    diffs.append({'key': 'items', 'what': f'count {len(a)} vs {len(b)}'})
                for x, y in zip(a, b):
                    if x != y:
                        diffs.append({'key': 'items', 'id': y.get('id'),
                                      'fields': sorted(f for f in set(x) | set(y) if x.get(f) != y.get(f))})
            else:
                diffs.append({'key': k})
    pc_m, pc_r = result.get('positive_control') or {}, ref.get('positive_control') or {}
    pc_same = {f: pc_m.get(f) == pc_r.get(f) for f in ('ok', 'inner_counts', 'caught', 'perturbations')}
    n_items = len(ref.get('items', []))
    return {'reference': {'path': ref_path, 'sha256': READS_ref}, 'compared_keys': cmp_keys,
            'not_compared_run_metadata': sorted(k for k in ref if k in REPRO_RUN_KEYS),
            'items_compared': n_items, 'differences': diffs, 'positive_control_same': pc_same,
            'verdict_counts_reference': ref.get('counts'), 'verdict_counts_this_run': result.get('counts'),
            'ok': not diffs and all(pc_same.values())}


# ----------------------------------------------------------------------------------------------------------------
def positive_control_b55d2c51():
    """The b55d2c51 control, unchanged: perturb one value in a scratch copy of the draft (s9.tex, Table S17 no-aging
    net saving without credit 323.3 -> 323.4) and one in a scratch copy of main.tex (Table 5 'Net saving without
    terminal credit' 131.8 -> 131.9); run the same audit on the copies in a subprocess; both must be reported as
    mismatches and nothing else may change."""
    tmp = tempfile.mkdtemp(prefix='wv8b_pc_')
    try:
        dd = os.path.join(tmp, 'draft')
        os.makedirs(dd)
        for part in ('s1', 's7', 's8', 's9'):
            shutil.copy(os.path.join(CFG['supp_dir'], f'{part}.tex'), dd)
        s9 = os.path.join(dd, 's9.tex')
        t = open(s9).read()
        old = 'Net saving without terminal credit & 323.3 & 229.5 & 131.8'
        assert t.count(old) == 1
        open(s9, 'w').write(t.replace(old, 'Net saving without terminal credit & 323.4 & 229.5 & 131.8'))
        ms = subprocess.run(['git', '-C', CLONE, 'show', f'{CFG["ms_commit"]}:main.tex'], capture_output=True,
                            text=True, check=True).stdout
        old_m = 'Net saving without terminal credit$^{\\text{a}}$} & 131.8     & 128.3'
        assert ms.count(old_m) == 1, ms.count(old_m)
        mp = os.path.join(tmp, 'main.tex')
        open(mp, 'w').write(ms.replace(old_m, 'Net saving without terminal credit$^{\\text{a}}$} & 131.9     & 128.3'))
        r = subprocess.run([sys.executable, os.path.abspath(__file__)] + inner_args(CFG, supp_dir=dd, ms_tex=mp),
                           capture_output=True, text=True)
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


def _plant_on_line(text, line, old, new):
    """replace the single occurrence of `old` on line `line` (1-based) of `text`"""
    lines = text.split('\n')
    ln = lines[line - 1]
    if ln.count(old) != 1:
        raise ValueError(f'plant: {old!r} occurs {ln.count(old)} times on line {line}')
    lines[line - 1] = ln.replace(old, new)
    return '\n'.join(lines)


def _bump_last_digit(tok):
    d = tok[-1]
    return tok[:-1] + str((int(d) + 1) % 10)


# the controls of the extended audit: (name, file, item id, kind, expected change)
PC_SPECS = (
    ('numeric_manuscript', 'main.tex', 'MS.T5.nsnc.0', 'numeric'),
    ('numeric_supplement', 's9.tex', 'S9.T17.Net saving without termi.A', 'numeric'),
    ('class_word', 'main.tex', 'CW.4.2.n9', 'class'),
    ('deleted_anchor', 'main.tex', 'MS.4.2.tn2030', 'delete'),
    ('moved_anchor', 'main.tex', 'MS.4.2.soh', 'move'),
)


def positive_controls(base):
    """Extended controls. Each runs the same audit (subprocess, --inner) on scratch copies of main.tex and of the
    supplement parts with ONE planted change and compares the inner result with this run, item by item:
      numeric_manuscript / numeric_supplement: the last digit of one audited value is changed -> exactly that item
        becomes 'mismatch', nothing else changes;
      class_word: the class word of one class-word check is flipped ('not significant' <-> 'significant') -> exactly
        that item becomes 'class-word mismatch';
      deleted_anchor: the anchor phrase of one audited value is deleted (its numbers stay) -> exactly the items on that
        anchor become 'anchor-missing' and their numbers appear as unclaimed tokens;
      moved_anchor: the sentence of one audited value is moved to the end of its section -> no verdict changes (the
        moved items keep their verdicts, with a new line number)."""
    base_items = {i['id']: i for i in base['items']}
    base_unclaimed = {(u['doc'], u['token']) for u in base['coverage']['unclaimed']}
    ms_text = subprocess.run(['git', '-C', CLONE, 'show', f'{CFG["ms_commit"]}:main.tex'], capture_output=True,
                             text=True, check=True).stdout if not CFG['ms_tex'] else open(CFG['ms_tex']).read()
    results, ok_all = [], True
    for name, fname, iid, kind in PC_SPECS:
        tmp = tempfile.mkdtemp(prefix='wv8d_pc_')
        rec = {'control': name, 'file': fname, 'item': iid, 'kind': kind}
        try:
            dd = os.path.join(tmp, 'supp')
            os.makedirs(dd)
            for part in ('s1', 's7', 's8', 's9'):
                shutil.copy(os.path.join(CFG['supp_dir'], f'{part}.tex'), dd)
            texts = {'main.tex': ms_text, 's9.tex': open(os.path.join(dd, 's9.tex')).read()}
            it = base_items.get(iid)
            if it is None or it.get('line') is None:
                raise ValueError(f'control item {iid} not audited in this run')
            t = texts[fname]
            expect = {}
            expect_unclaimed = set()
            if kind == 'numeric':
                old = it['text_value'].lstrip('-')
                new = _bump_last_digit(old)
                t = _plant_on_line(t, it['line'], old, new)
                rec.update(old=old, new=new, line=it['line'])
                expect = {iid: 'mismatch'}
            elif kind == 'class':
                old = it['text_value']
                new = 'significant' if old.startswith('not significant') else 'not significant'
                old_w = 'not significant' if old.startswith('not significant') else old
                t = _plant_on_line(t, it['line'], old_w, new)
                rec.update(old=old_w, new=new, line=it['line'])
                expect = {iid: 'class-word mismatch'}
            elif kind == 'delete':
                anchor = ITEM_META[iid]['anchor_used']
                if t.count(anchor) != 1:
                    raise ValueError(f'anchor {anchor!r} occurs {t.count(anchor)} times')
                t = t.replace(anchor, ' ')
                same_anchor = [j for j in base['items'] if (ITEM_META.get(j['id']) or {}).get('anchor_used') == anchor
                               and (ITEM_META.get(j['id']) or {}).get('doc') == 'main.tex']
                expect = {j['id']: 'anchor-missing' for j in same_anchor}
                expect_unclaimed = {('main.tex', j['text_value']) for j in same_anchor}
                rec.update(deleted=anchor, items_on_anchor=sorted(expect))
            elif kind == 'move':
                sent = ITEM_META[iid]['sentence']
                if t.count(sent) != 1:
                    raise ValueError(f'sentence occurs {t.count(sent)} times')
                t = t.replace(sent, '', 1)
                end_marker = '\\subsection{\\textcolor{blue}{Effect of Battery Degradation}}'
                if t.count(end_marker) != 1:
                    raise ValueError('section end marker not unique')
                t = t.replace(end_marker, '\\textcolor{blue}{\n    ' + sent + '\n}\n\n' + end_marker)
                rec.update(moved=sent)
                expect = {}
            mp = os.path.join(tmp, 'main.tex')
            open(mp, 'w').write(texts['main.tex'] if fname != 'main.tex' else t)
            if fname == 's9.tex':
                open(os.path.join(dd, 's9.tex'), 'w').write(t)
            r = subprocess.run([sys.executable, os.path.abspath(__file__)] + inner_args(CFG, supp_dir=dd, ms_tex=mp),
                               capture_output=True, text=True)
            inner = json.loads(r.stdout.strip().splitlines()[-1])
            in_items = {i['id']: i for i in inner['items']}
            changed = {k: (base_items[k]['verdict'] if k in base_items else None, in_items[k]['verdict'] if k in in_items else None)
                       for k in set(base_items) | set(in_items)
                       if (base_items.get(k) or {}).get('verdict') != (in_items.get(k) or {}).get('verdict')}
            in_unclaimed = {(u['doc'], u['token']) for u in inner['unclaimed']}
            new_unclaimed = sorted(in_unclaimed - base_unclaimed)
            got = {k: v[1] for k, v in changed.items()}
            ok = (got == expect) and (set(new_unclaimed) == expect_unclaimed) and r.returncode in (0, 1)
            if kind == 'move':
                rec['moved_items_lines'] = {k: (base_items[k]['line'], in_items[k]['line']) for k in in_items
                                            if k in base_items and base_items[k]['line'] != in_items[k]['line']
                                            and k.startswith('MS.4.2')}
                ok = ok and iid in rec['moved_items_lines'] and in_items[iid]['verdict'] == base_items[iid]['verdict']
            rec.update(expected_changes=expect, observed_changes={k: list(v) for k, v in changed.items()},
                       expected_new_unclaimed=sorted(expect_unclaimed), observed_new_unclaimed=new_unclaimed,
                       inner_returncode=r.returncode, stderr_tail=r.stderr[-800:], ok=ok)
        except Exception as ex:   # a control that cannot be set up fails loudly
            rec.update(ok=False, error=repr(ex))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        ok_all = ok_all and rec['ok']
        results.append(rec)
    return {'controls': results, 'scratch_dirs_removed_after': True, 'ok': ok_all}


# ----------------------------------------------------------------------------------------------------------------
MS_SCOPE = ['abstract', 'highlights', 'sec4', 'concl', 'tabC1', 'tabC2', 'tabC3', 'tabC4', 'tabC5']


def run_audit(draft_dir, ms_path):
    ITEMS.clear()
    DESCRIPTORS.clear()
    DESCRIPTOR_MISSES.clear()
    ANCHOR_ERRORS.clear()
    CLASS_CLAIMED.clear()
    ITEM_META.clear()
    CLASS_LISTED.clear()
    legacy = CFG['scope'] == 'b55d2c51'
    # ---------------- texts
    if ms_path is None:
        ms_text = subprocess.run(['git', '-C', CLONE, 'show', f'{CFG["ms_commit"]}:main.tex'], capture_output=True,
                                 text=True, check=True).stdout
        ms_label = f'git -C {CLONE} show {CFG["ms_commit"]}:main.tex'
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
    ms_scope = list(MS_SCOPE)
    if not legacy:
        # Appendix C (text and tables): from its \section to the next \section (any), located by its label
        li = M.text.index('\\label{app:sensitivity_details}')
        s_ = M.text.rindex('\\section', 0, li)
        e_ = M.text.index('\\section', li)
        M.regions['appC'] = (s_, e_)
        ms_scope.append('appC')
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
    if not legacy:
        audit_appendix_c(M, R, V, S, rec)
        audit_class_words(M, R, V, S, rec, ms_scope)
    audit_s9(S9, R, V, S)
    audit_s7(S7, R, V, S, rec)
    audit_s8(S8, R, V, S, rec)
    figs2 = audit_fig_s2(rec)
    carried = audit_carried(draft_dir)

    # ---------------- generic labels (price levels, discount-rate labels of table rows) -- listed, not values
    for doc, rids in ((M, ms_scope), (S9, ['s9'])):
        for rid in rids:
            label_pass(doc, rid)
    # ---------------- coverage
    coverage = {'unclaimed': [], 'descriptors': DESCRIPTORS, 'descriptor_anchor_misses': DESCRIPTOR_MISSES, 'anchor_errors': ANCHOR_ERRORS, 'regions': {}}
    scope_docs = [(M, ms_scope), (S9, ['s9'])]
    for doc, rids in scope_docs:
        seen = set()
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
                if t['start'] in seen:      # a token inside two overlapping regions (Appendix C and its tables)
                    continue
                seen.add(t['start'])
                coverage['unclaimed'].append({'doc': doc.name, 'region': rid, 'line': doc.line_of(t['start']),
                                              'token': t['raw'],
                                              'context': doc.text[max(0, t['start'] - 60):t['end'] + 30]})
            coverage['regions'][f'{doc.name}:{rid}'] = {'numeric_tokens': len(toks), 'structural': n_struct}
    # S7 rows E67-E73 and S8 new rows: every numeric token of the audited cells is claimed by construction (cell-based)
    if not legacy:
        coverage['class_words'] = class_word_coverage(M, ms_scope)
        coverage['class_words_unclaimed'] = [c for c in coverage['class_words'] if c['status'] == 'unclaimed']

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
    out = {'counts': counts, 'items': ITEMS, 'coverage': coverage, 'figure_s2_check': figs2,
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
    if not legacy:
        for it in ITEMS:
            if it['id'] in ITEM_META and 'anchor' not in it:
                it['anchor'] = ITEM_META[it['id']]['anchor_used']
        out['class_word_self_test'] = dict(CLASS_SELF_TEST)
        out['rules']['class_words'] = CLASS_WORD_RULE
        out['rules']['anchor_missing'] = ('an audited value whose anchor phrase (any listed alternative), numeric token '
                                          'or table row is not found is an item with verdict anchor-missing; its numbers, '
                                          'if still present, are unclaimed tokens')
    return out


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
    put('sp_pair_n7_n5', sp7['F'] - sp5['F'], cb('sp_n5') + cb('sp_n7'))   # sources corrected in v8b (were sp_x0)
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
    if CFG['scope'] != 'b55d2c51':      # W-v8f (Planner ruling on the dry run): the same mean in GiB (2^30 B)
        put('sp_rss_gib_mean', sum(er_rss) / 3 / 2 ** 30,
            [dict(e['er_src'], key='/peak_rss/child_python_process_ru_maxrss (/2^30)') for e in (spx, sp5, sp7)])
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
    launch_mem = []     # W-v8g: (launch record, /real_launch_preflight/memory/hw_memsize_gib), extended scope only
    for fname, fv in fam.items():
        fw, fe = 0.0, 0
        for L in fv['launches']:
            lp = L['launch_record']
            lr = J(lp)
            fw += lr['wall_s']
            launch_mem.append((lp, ((lr.get('real_launch_preflight') or {}).get('memory') or {}).get('hw_memsize_gib')))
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
    if CFG['scope'] != 'b55d2c51':      # W-v8g: the machine memory as recorded at run time by the launch records
        mvals = sorted({v for _, v in launch_mem if v is not None})
        put('hw_mem_gib_launch', mvals[0] if len(mvals) == 1 else None,
            [src(lp, '/real_launch_preflight/memory/hw_memsize_gib') for lp, v in launch_mem if v is not None])
        summary['hw_mem_gib_launch_records'] = {
            'launch_records': len(launch_mem), 'with_hw_memsize_gib': sum(v is not None for _, v in launch_mem),
            'values': mvals, 'without_field': [lp for lp, v in launch_mem if v is None],
            'note': 'the main-campaign launch records of ms_accounting_v2 block a; the scenario-set launchers record no '
                    'total machine memory (only vm_stat page counts)'}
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
    if CFG['scope'] != 'b55d2c51':
        build_records_extended(Rr, E, put, cb, cl, pce, pce_p)
    return {'R': Rr, 'E': E, 'summary': summary}


def build_records_extended(Rr, E, put, cb, cl, pce, pce_p):
    """records used only by the extended scope (Appendix C text, class words); the b55d2c51 records are untouched"""
    # reference unit (n7, 1x, cycling and calendar aging): stored-energy limits = 10 % / 90 % of the available energy of
    # the 2025 and 2035 planning periods (rated 1 MWh), SoH at the end of the 2035 period
    n7 = E['n7_1x']
    c7 = n7['pct']['7']
    for yr in ('2025', '2035'):
        k_ = f'/per_cohort_throughput/7/2025|{yr}/e_available_mwh'
        ea = c7[f'2025|{yr}']['e_available_mwh']
        srcs = [dict(n7['cb_src'], key=k_), src('definitions.py', 'ENERGY_STORAGE_MIN_ENERGY_STORED / MAX')]
        put(f'ru_soc_lo_{yr}', ea * V_(Rr, 'ENERGY_STORAGE_MIN_ENERGY_STORED'), srcs)
        put(f'ru_soc_hi_{yr}', ea * V_(Rr, 'ENERGY_STORAGE_MAX_ENERGY_STORED'), srcs)
    put('ru_soh_end_2035_cc', c7['2025|2035']['soh_cumul'],
        [dict(n7['cb_src'], key='/per_cohort_throughput/7/2025|2035/soh_cumul')])
    # numerical terms of the reference unit (1x) from the reference-unit aging evaluation (its baseline row is the
    # same evaluation directory)
    rl_p = f'{P56}/degr_ladder_2x_eval_v1/degr_ladder_eval.json'
    rl = J(rl_p)
    idx = [i for i, r in enumerate(rl['rows']) if r.get('eval_dir') == n7['dir']]
    if len(idx) == 1:
        r = rl['rows'][idx[0]]
        n7.update(PR=r['V']['PR'], G=r['V']['G'], A=r['V']['A'], S_rec=r['V']['S'], gates_ok=bool(r.get('gates_pass')),
                  terms_src=src(rl_p, f'/rows[{idx[0]}]/V; /rows[{idx[0]}]/gates_pass (eval_dir = {n7["dir"]})'))
        x0 = E['x0_1x']
        put('V_n7_x0', vpair(n7, x0), [n7['pc_src'], x0['pc_src'], n7['terms_src'], x0['terms_src']])
        put('A_n7_x0', n7['A'] + x0['A'], [n7['terms_src'], x0['terms_src']])
        put('gates_n7_x0', bool(n7['gates_ok'] and x0['gates_ok']), [n7['terms_src'], x0['terms_src']])
    # scenario set: stability term of the n7 - x0 pair (sum of the two ranges nu)
    put('sp_nu_n7_x0', E['sp_n7']['nu'] + E['sp_x0']['nu'], [E['sp_n7']['pc_src'], E['sp_x0']['pc_src']])
    # 1.5x pair 1.25 MVA - selected (F difference = ns(selected) - ns(1.25 MVA))
    put('pair_125_n5_15', V_(Rr, 'ns_n5_15') - V_(Rr, 'ns_n5p125_15'), Rr['ns_n5_15'][1] + Rr['ns_n5p125_15'][1])


def V_(Rr, n):
    return Rr[n][0]


# ----------------------------------------------------------------------------------------------------------------
# manuscript at 0094530
# ----------------------------------------------------------------------------------------------------------------
def audit_manuscript(M, R, V, S):
    O = f"manuscript@{CFG['ms_commit']}"
    K = 1e3
    Mi = 1e6
    MS_POS = (0, 1, 2, 3)

    def a(rid, iid, loc, anchor, k, rn, scale=K, sign=1.0, occ='unique', note=None, magnitude=False, nd=None):
        t = M.token_after(rid, anchor, k, occ)
        meta(iid, M, rid, anchor, occ)
        return add(O, M, rid, iid, loc, t, V(rn) if rn in R else None, S(rn) if rn in R else [], scale=scale,
                   sign=sign, note=note, magnitude=magnitude, nd=nd)
    a = safe(a, O, M, MS_POS)

    def pct(rid, iid, loc, anchor, k, rn, occ='unique', note=None, nd=None):
        return a(rid, iid, loc, anchor, k, rn, scale=0.01, occ=occ, note=note, nd=nd)
    pct = safe(pct, O, M, MS_POS)

    def claim(rid, iid, loc, anchor, text_value, holds, detail, srcs, rule, occ='unique', note=None, k=None):
        p, used = M.find_alt(rid, anchor, occ)
        span = (p, p + len(used))
        meta(iid, M, rid, anchor, occ)
        if k is not None:
            t = M.token_after(rid, anchor, k, occ)
            span = (t['start'], t['end'])
        return add_claim(O, M, rid, iid, loc, span, text_value, holds, detail, srcs, rule, note)
    claim = safe(claim, O, M, MS_POS)

    sel_ok = 'n5_y2030_p1_e4' in V('selected_label')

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
    plan_desc = safe(plan_desc, O, M, MS_POS)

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
    a('sec4', 'MS.4.3.opA', '4.3: operating savings no aging', ('Operating savings decline from ', 'The operating savings of the selected plan are '), 0, 'opsave_A')
    a('sec4', 'MS.4.3.opB', '4.3: operating savings cycling only', ('Operating savings decline from ', 'The operating savings of the selected plan are '), 1, 'opsave_B')
    a('sec4', 'MS.4.3.opC', '4.3: operating savings C&C', ('Operating savings decline from ', 'The operating savings of the selected plan are '), 2, 'opsave_n5')
    pct('sec4', 'MS.4.3.7', '4.3: cycling aging reduction', ('cycling alone reduces these savings by ', 'Cycling aging thus reduces them by '), 0, 'pc_red_cyc')
    pct('sec4', 'MS.4.3.8', '4.3: calendar further reduction', ('adding calendar aging accounts for a further ', 'Cycling aging thus reduces them by 7\\%, and calendar aging by a further '), 0, 'pc_red_cal')
    pct('sec4', 'MS.4.3.15', '4.3: total reduction', ('for a combined reduction of ', 'which amounts to a total reduction of '), 0, 'pc_red_total')
    a('sec4', 'MS.4.3.ncA', '4.3: net saving w/o credit no aging', ('Without terminal credit, the net saving falls from ', 'without terminal credit, it falls from '), 0, 'nsnc_A')
    a('sec4', 'MS.4.3.ncC', '4.3: net saving w/o credit cycling only', ('Without terminal credit, the net saving falls from ', 'without terminal credit, it falls from '), 1, 'nsnc_C')
    a('sec4', 'MS.4.3.ncB', '4.3: net saving w/o credit C&C', ('Without terminal credit, the net saving falls from ', 'without terminal credit, it falls from '), 2, 'nsnc_n5')
    claim('sec4', 'MS.4.3.half', '4.3: less than half of the net saving', ('with less than half the no-aging net saving', 'but with less than half of the net saving'),
          'less than half', V('nsnc_n5') / V('nsnc_A') < 0.5, {'ratio': V('nsnc_n5') / V('nsnc_A')},
          S('nsnc_n5', 'nsnc_A'), 'nsnc(C&C) / nsnc(no aging) < 0.5')
    a('sec4', 'MS.4.3.soh2030', '4.3: SoH end 2030-34', ('SoH falls to ', 'the SoH of the unit is '), 0, 'soh_base_2030', scale=1)
    descriptor(M, 'sec4', ('SoH falls to 0.878 at the end of ', 'the SoH of the unit is 0.878 at the end of the '), [0, 1], 'period label 2030--2034')
    a('sec4', 'MS.4.3.soh2035', '4.3: SoH end of horizon', ('at the end of 2030--2034 and to ', 'at the end of the 2030--2034 period and '), 0, 'soh_base_2035', scale=1)
    a('sec4', 'MS.4.3.minsoh', '4.3: minimum SoH', ('remaining above the minimum of ', 'so the minimum of '), 0, 'min_soh', scale=1)
    a('sec4', 'MS.4.3.efcA', '4.3: EFC no aging', ('Across the two periods, utilization falls from ', 'reduces utilization, from '), 0, 'efc_A_2030', scale=1,
      note='text gives one value for both periods; record 2030 and 2035 values checked separately (MS.4.3.efcA2)')
    a('sec4', 'MS.4.3.efcA2', '4.3: EFC no aging (2035-39 period)', ('Across the two periods, utilization falls from ', 'reduces utilization, from '), 0, 'efc_A_2035', scale=1)
    a('sec4', 'MS.4.3.efcC1', '4.3: EFC C&C 2030-34', (At('Across the two periods, utilization falls from ', 3), 'equivalent full cycles per day without aging to '), 0, 'efc_base_2030', scale=1)
    a('sec4', 'MS.4.3.efcC2', '4.3: EFC C&C 2035-39', (At('Across the two periods, utilization falls from ', 4), 'equivalent full cycles per day without aging to '), 1, 'efc_base_2035', scale=1)
    a('sec4', 'MS.4.3.efcB1', '4.3: EFC cycling only 2030-34', (At('Across the two periods, utilization falls from ', 1), 'the unit performs '), 0, 'efc_B_2030', scale=1)
    a('sec4', 'MS.4.3.efcB2', '4.3: EFC cycling only 2035-39', (At('Across the two periods, utilization falls from ', 2), 'the unit performs '), 1, 'efc_B_2035', scale=1)
    a('sec4', 'MS.F.soh.min', 'Fig. (SoH selected unit) caption: minimum SoH', 'The dash-dotted line marks the minimum SoH of ', 0, 'min_soh', scale=1, occ=0)
    a('sec4', 'MS.4.3.tvC', '4.3: credit C&C', ('The notional terminal credit increases from ', 'it increases from '), 0, 'TV_n5')
    a('sec4', 'MS.4.3.tvB', '4.3: credit cycling only', ('The notional terminal credit increases from ', 'it increases from '), 1, 'TV_B')
    a('sec4', 'MS.4.3.tvA', '4.3: credit no aging', ('The notional terminal credit increases from ', 'it increases from '), 2, 'TV_A')
    a('sec4', 'MS.4.3.nswB', '4.3: net saving with credit cycling only', (At('The corresponding net savings with credit are ', 1), 'With the credit included, the net saving would be '), 0, 'nswc_B')
    a('sec4', 'MS.4.3.nswA', '4.3: net saving with credit no aging', (At('The corresponding net savings with credit are ', 2), 'With the credit included, the net saving would be '), 1, 'nswc_A')
    a('sec4', 'MS.4.3.nswC', '4.3: net saving with credit C&C', (At('The corresponding net savings with credit are ', 0), 'With the credit included, the net saving would be '), 2, 'ns_n5')
    plan_desc('sec4', 'MS.4.3.ru', '4.3: reference unit (MVA, MWh, node, year)', 'for the reference unit of ', [0, 1, 2, 3], plan='n7_y2025_p0.25_e1')
    pct('sec4', 'MS.4.3.21', '4.3: reference unit reduction', ('Its operating savings are ', 'cycling and calendar aging reduce the operating savings by '), 0, 'ru_red_total')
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
    claim('sec4', 'MS.4.5.three', '4.5: three evaluations (Part C)', ('Three additional evaluations for the selected plan', 'Three evaluations of the selected plan'), 'Three',
          V('pc_n_evals') == 3, {'n': V('pc_n_evals')}, S('pc_n_evals'), 'count')
    a('sec4', 'MS.4.5.pch', '4.5: Part C hours (launch wall)', ('ran in parallel and took ', 'alternative aging settings took a further '), 0, 'pc_wall_h', scale=1)
    a('sec4', 'MS.4.5.pchq', '4.5: Part C hours (queue-log bracket)', ('ran in parallel and took ', 'alternative aging settings took a further '), 0, 'pc_queue_h', scale=1)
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
    if CFG['scope'] == 'b55d2c51':      # the b55d2c51 audit (0094530, "16 GB"): decimal GB, reproduced bitwise
        a('sec4', 'MS.4.5.gb', '4.5: scenario-set memory (about, GB)', 'uses about ', 0, 'sp_rss_gb_mean', scale=1,
          note='mean child peak RSS over the three SP evaluations in GB (1e9 B); in GiB the same is 15.3')
    else:       # W-v8f (Planner ruling on the dry run 6b5afa2f): binary units, as the paper's "32 GB" (32 GiB machine)
        a('sec4', 'MS.4.5.gb', '4.5: scenario-set memory (about, GB = GiB)', 'uses about ', 0, 'sp_rss_gib_mean',
          scale=1, note='unit: GiB (2^30 B), the unit of the paper\'s "32 GB" (hw.memsize 34,359,738,368 B = 32 GiB); '
                        'mean child peak RSS over the three SP evaluations = 16.455e9 B = 15.3 GiB (16.5 GB decimal)')
        # W-v8g (final at b5e6550, "32~GiB" l. 1550, "about 15~GiB" l. 1556): the machine memory against the launch
        # records (run time; MS.4.5.mem keeps the accounting-time sysctl), and the unit written after each of the two
        # memory tokens (unit_check)
        a('sec4', 'MS.4.5.mem_l', '4.5: machine memory (GiB), launch records', 'Apple M2~Max processor (', 1,
          'hw_mem_gib_launch', scale=1,
          note='record /real_launch_preflight/memory/hw_memsize_gib of the main-campaign launch records (all equal); '
               'the scenario-set launchers record no total memory')
        unit_check(M, ('MS.4.5.mem', 'MS.4.5.mem_l', 'MS.4.5.gb'), ('GiB', 'GB'))
    for j, (rn, exp) in enumerate((('cal_rel_A', -7), ('cal_rel_B', -6))):
        with anchor_block(O, M, 'sec4', f'MS.4.5.rel{j}', f'4.5: coordinated vs centralized relative difference {j + 1}'):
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
    claim('sec4', 'MS.4.6.half', '4.6 (ii): no investment at half the base prices', ('At half the base flexibility prices, the search retains the plan without storage', 'no investment is selected at half the base prices'),
          'half', 'x0' in V('selected_label_05'), {'chosen_label_0.5x': V('selected_label_05')}, S('selected_label_05'), 'search result')
    descriptor(M, 'sec4', ('the search retains the plan without storage. At ', 'whereas the net saving more than doubles at '), [0], 'price-level label 1.5x')
    claim('sec4', 'MS.4.6.double', '4.6 (ii): net saving more than doubles at 1.5x', ('the net saving of the same fixed investment more than doubles', 'the net saving more than doubles'),
          'ratio > 2', V('ratio_15_over_1') > 2, {'ratio': V('ratio_15_over_1')}, S('ratio_15_over_1'), 'ratio > 2')
    pct('sec4', 'MS.4.6.62', '4.6 (iii): 62%', ('procurement accounts for most operating savings, and ', 'among the three distribution networks, since '), 0, 'share_node79')
    claim('sec4', 'MS.4.6.2030', '4.6 (iv): 2030 the earliest affordable year', ('The budget makes ', 'the installation year is determined by the budget, '),
          '2030', V('I_n5_2025') > V('budget') >= V('I_n5'), {'I_2025': V('I_n5_2025'), 'I_2030': V('I_n5')},
          S('I_n5_2025', 'I_n5', 'budget'), 'I(2025) > B >= I(2030)', k=0)
    pct('sec4', 'MS.4.6.15', '4.6 (v): 15%', ('cycling and calendar aging reduce operating savings by ', 'reduce the operating savings of the selected plan by '), 0, 'pc_red_total')
    a('sec4', 'MS.4.6.ncA', '4.6 (v): 323.3', ('reduce net savings without terminal credit from ', 'its net saving without terminal credit from '), 0, 'nsnc_A', occ=0)
    a('sec4', 'MS.4.6.ncC', '4.6 (v): 131.8', ('reduce net savings without terminal credit from ', 'its net saving without terminal credit from '), 1, 'nsnc_n5', occ=0)
    claim('sec4', 'MS.4.6.8', '4.6 (vi): positive for discount rates up to 8%', ('at the tested discount rates up to ', 'for discount rates of up to '), '8%',
          V('dr_n5_8') > 0 and V('dr_n5_5') > 0, {'5%': V('dr_n5_5'), '8%': V('dr_n5_8')}, S('dr_n5_8'),
          'fixed-operation net saving > 0 at 5 % and 8 %', k=0, occ=0)
    # ---------------- 4.7
    a('sec4', 'MS.4.7.108', '4.7: 108-bus', 'The case study covers one ', 0, 'n_bus', scale=1)
    # ---------------- Conclusions
    a('concl', 'MS.C.108', 'Conclusions: 108-bus', 'In the ', 0, 'n_bus', scale=1)
    plan_desc('concl', 'MS.C.plan', 'Conclusions: selected plan (MVA, MWh, node, year)', 'the search selected a ', [0, 1, 2, 3])
    a('concl', 'MS.C.182', 'Conclusions: net saving', ('It saved ', 'with a net saving of '), 0, 'ns_n5')
    descriptor(M, 'concl', ('the search retained the plan without storage. At ', 'while at '), [0], 'price-level label 1.5x')
    claim('concl', 'MS.C.double', 'Conclusions: more than doubled at 1.5x', ('yielded more than twice its net saving', 'the net saving of the selected plan more than doubled'),
          'ratio > 2', V('ratio_15_over_1') > 2, {'ratio': V('ratio_15_over_1')}, S('ratio_15_over_1'), 'ratio > 2')
    a('concl', 'MS.C.sp', 'Conclusions: scenario set net saving', ('with common storage schedules, the net saving was ', 'Under the scenario set, the net saving was '), 0, 'sp_ns_n5')
    pct('concl', 'MS.C.11', 'Conclusions: 11% lower', ('with common storage schedules, the net saving was 163.0~k\\euro{}, ', 'Under the scenario set, the net saving was 163.0~k\\euro{}, '), 0, 'sp_rel_lower')
    claim('concl', 'MS.C.8', 'Conclusions: up to 8%', ('at the tested discount rates up to ', 'at discount rates of up to '), '8%', V('dr_n5_8') > 0,
          {'8%': V('dr_n5_8')}, S('dr_n5_8'), 'fixed-operation net saving > 0 at 8 %', k=0)
    pct('concl', 'MS.C.15', 'Conclusions: 15%', 'cycling and calendar aging reduced operating savings by ', 0, 'pc_red_total')
    a('concl', 'MS.C.ncA', 'Conclusions: 323.3', ('reduced net savings without terminal credit from ', 'the net saving without terminal credit from '), 0, 'nsnc_A')
    a('concl', 'MS.C.ncC', 'Conclusions: 131.8', ('reduced net savings without terminal credit from ', 'the net saving without terminal credit from '), 1, 'nsnc_n5')
    pct('concl', 'MS.C.21', 'Conclusions: 21% (reference unit)', ('and recorded a ', 'the reduction in operating savings was '), 0, 'ru_red_total')
    pct('concl', 'MS.C.12.2', 'Conclusions: 12.2%', ('coordination reduced operating costs by ', 'coordinated operation reduced operating costs by '), 0, 'b_pct')
    # ---------------- Table C.1
    for j, lvl in enumerate(('05', '075', '1x', '15')):
        a('tabC1', f'MS.C1.F0.{lvl}', f'Table C.1: F(0) at {lvl}', 'Without storage, total cost (M\\euro{})}} & ', j,
          {'1x': 'F0_1x'}.get(lvl, f'F0_{lvl}'), scale=Mi)
    descriptor(M, 'tabC1', '\\textcolor{blue}{', [0], 'price-level label 0.5x', occ=8)
    for plan, nm, rowanchor in (('n5_y2030_p1_e4', 'n5', '1.00    & 4.00 & 5 & 2030$^{\\text{a}}$ & '),
                                ('n5_y2030_p1.25_e4', 'n5p125', '1.25    & 4.00 & 5 & 2030              & '),
                                ('n9_y2030_p1_e4', 'n9', '1.00    & 4.00 & 9 & 2030              & '),
                                ('n7_y2025_p0.25_e1', 'n7', '0.25    & 1.00 & 7 & 2025$^{\\text{b}}$ & ')):
        with anchor_block(O, M, 'tabC1', f'MS.C1.plan.{nm}', f'Table C.1: plan columns ({plan})', rowanchor):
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

    def a(iid, loc, anchor, k, rn, scale=K, sign=1.0, occ='unique', note=None):
        t = D.token_after('s9', anchor, k, occ)
        return add(O, D, 's9', iid, loc, t, V(rn), S(rn), scale=scale, sign=sign, note=note)
    a = safe(a, O, D, (None, 0, 1, 2))

    def claim(iid, loc, anchor, text_value, holds, detail, srcs, rule, occ='unique', k=None):
        p, used = D.find_alt('s9', anchor, occ)
        span = (p, p + len(used))
        if k is not None:
            t = D.token_after('s9', anchor, k, occ)
            span = (t['start'], t['end'])
        return add_claim(O, D, 's9', iid, loc, span, text_value, holds, detail, srcs, rule)
    claim = safe(claim, O, D, (None, 0, 1, 2))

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
    with anchor_block(O, D, 's9', 'S9.T15', 'Table S15 (by period and season): table label / row anchors', '\\label{tab:supp-savings-period-season}'):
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
    with anchor_block(O, D, 's9', 'S9.T16', 'Table S16 (by network): table label / row anchors', '\\label{tab:supp-savings-network}'):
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
    with anchor_block(O, D, 's9', 'S9.T16.header', 'Table S16 header (node labels)', 'Planning period & ADN node~'):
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
        with anchor_block(O, D, 's9', f'S9.T17.{lab.strip(" &$")[:24]}', f'Table S17 row {lab.strip(" &")}', lab):
            for j, c in enumerate(cols):
                t = D.token_after('s9', lab, j)
                add(O, D, 's9', f'S9.T17.{lab.strip(" &$")[:24]}.{c}', f'Table S17: {lab.strip(" &")} ({c})', t, V(km[c]), S(km[c]), scale=sc)
    for lab, pref, sc in (('Equivalent full cycles per day & ', 'efc', 1), ('SoH at the end of the period & ', 'soh', 1),
                          ('Available energy (MWh) & ', 'eav', 1)):
        with anchor_block(O, D, 's9', f'S9.T17.{pref}', f'Table S17 row {lab.strip(" &")}', lab):
            j = 0
            for c in cols:
                for yr in ('2030', '2035'):
                    t = D.token_after('s9', lab, j)
                    add(O, D, 's9', f'S9.T17.{pref}.{c}.{yr}', f'Table S17: {pref} ({c}, {yr})', t, V(f'{pref}_{c}_{yr}'),
                        S(f'{pref}_{c}_{yr}'), scale=sc)
                    j += 1
    # Table S17 E-number rows: the mapping of setting -> evaluation is checked in the S7 audit (E71-E73 identities)
    for lab in ('Evaluation (credit in the objective) & ', 'Evaluation without the credit & '):
        with anchor_block(O, D, 's9', 'S9.T17.Erows', f'Table S17 row {lab.strip(" &")}', lab):
            p = D.find('s9', lab) + len(lab)
            for t in tokens2(D.text, p, D.text.index('\\\\', p)):
                DESCRIPTORS.append({'doc': D.name, 'region': 's9', 'line': D.line_of(t['start']), 'token': t['raw'],
                                    'anchor': lab, 'reason': 'E-number row reference (identity checked in S7 audit)'})
                D.claimed.append((t['start'], t['end'], 'descriptor'))
    # Table S18 pairs
    # V of the two no-credit pairs: Planner ruling on W-v8b (credit form, the classifier of record) from draft 2 on;
    # the b55d2c51 audit of draft 1 used the no-credit form (--nc-pair-v-form no-credit reproduces it)
    vac, vcn = (('V_A_C_nc', 'V_C_notv_nc') if CFG['nc_pair_v_form'] == 'no-credit' else ('V_A_C', 'V_C_notv'))
    pairs = (('No aging $-$ Cycling aging only (E71, E72) & operating savings & ', 'opsave_A', 'opsave_B', 'V_A_B', 'op'),
             ('Cycling aging only $-$ Cycling and calendar aging (E72, E23) & operating savings & ', 'opsave_B', 'opsave_n5', 'V_B_base', 'op'),
             ('No aging $-$ Cycling and calendar aging (E71, E23) & operating savings & ', 'opsave_A', 'opsave_n5', 'V_A_base', 'op'),
             ('No aging $-$ Cycling aging only, re-optimized without the credit (E71, E73) & net saving without terminal credit & ', 'nsnc_A', 'nsnc_C', vac, 'nc'),
             ('Cycling aging only, re-optimized without the credit $-$ Cycling and calendar aging, re-optimized without the credit (E73, E54) & net saving without terminal credit & ', 'nsnc_C', 'nsnc_n5', vcn, 'nc'),
             ('Cycling aging only $-$ Cycling aging only, re-optimized without the credit (E72, E73) & operating savings & ', 'opsave_B', 'opsave_C', 'V_B_C', 'op'))
    for i, (lab, k1, k2, kv, kind) in enumerate(pairs):
        with anchor_block(O, D, 's9', f'S9.T18.{i + 1}', f'Table S18 row {i + 1}', lab):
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
                note='no-credit form (nu of I + Q)' if (kind == 'nc' and CFG['nc_pair_v_form'] == 'no-credit')
                else 'credit form (nu of I + Q - C)')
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
        with anchor_block(O, D, 's9', f'S9.T19.{plan}', f'Table S19 row {plan}', lab):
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
        with anchor_block(O, D, 's7', f'S7.{eid}', f'{eid}: cost and terms rows', eid):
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
    locmap = CFG['locmap']
    with open(locmap) as f:
        new_rows = [r['v8_no'] for r in csv.DictReader(f) if r['v7_no'] == 'new']
    READS[locmap] = sha(locmap)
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
    if CFG['scope'] != 'b55d2c51':
        # the location map must describe this supplement: its v8 row numbers = the D-rows of s8.tex
        rows_tex = sorted(set(re.findall(r'(?m)^(D\d+) & ', D.text)), key=lambda x: int(x[1:]))
        with open(locmap) as f:
            # W-v8f: the build's v7 -> v8 map also lists the dropped v7 rows (status dropped, no v8 number)
            rows_map = sorted({r['v8_no'] for r in csv.DictReader(f) if r['v8_no']}, key=lambda x: int(x[1:]))
        ITEMS.append({'id': 'S8.rowset', 'object': O, 'region': 's8', 'location': 'S8 rows (D-numbers) vs the location map',
                      'line': None, 'text_value': f'{len(rows_tex)} rows {rows_tex[0]}..{rows_tex[-1]}',
                      'record_value': f'{len(rows_map)} rows in {locmap}', 'sources': [src(locmap, 'v8_no')],
                      'rounding_rule': 'set equality', 'verdict': 'match' if rows_tex == rows_map else 'mismatch',
                      'note': None if rows_tex == rows_map else {'only_tex': sorted(set(rows_tex) - set(rows_map)),
                                                                 'only_map': sorted(set(rows_map) - set(rows_tex))}})
    missing = [r for r in new_rows if r not in spec]
    if missing:
        raise KeyError(f'S8 new rows without a recomputation: {missing}')
    for rid in new_rows:
        with anchor_block(O, D, 's8', f'S8.{rid}', f'{rid}: row', rid):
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
    V8ZIP_ = CFG['supp_zip']
    z8, z7 = zipfile.ZipFile(V8ZIP_), zipfile.ZipFile(V7ZIP)
    READS[V8ZIP_], READS[V7ZIP] = sha(V8ZIP_), sha(V7ZIP)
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
                              'sources': [src(V8ZIP_, 'S1_market_scenarios.csv'), src(V7ZIP, 'S1_market_scenarios.csv')]})
    # expected value of the Expert check: 2025 Spring h00 expected profile 48.90 EUR/MWh at 0.5x -> 97.80 at 1x
    exp_rows = [r for r in r8 if r['year'] == '2025' and r['season'] == 'Spring' and r['price'] == 'flexibility'
                and 'expected' in r['profile']]
    if exp_rows:
        v = float(exp_rows[0]['h00'])
        out['checks'].append({'id': 'S2data.spring_h00', 'location': 'S1_market_scenarios.csv 2025 Spring flexibility expected h00',
                              'text_value': repr(v), 'record_value': '97.80 (2 x 48.90, TASKS Expert check)',
                              'verdict': 'match' if f'{v:.2f}' == '97.80' else 'mismatch', 'sources': [src(V8ZIP_, 'S1_market_scenarios.csv')]})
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
    s1p = os.path.join(CFG['supp_dir'], 's1.tex')
    s1 = open(s1p).read()
    if CFG['scope'] == 'b55d2c51':
        has = ('multiplied by 2' in s1) and ('base level (1$\\times$)' in s1)
        out['checks'].append({'id': 'S2data.s1_text', 'location': 's1.tex text and Fig. S2 caption',
                              'text_value': 'the base prices are these profiles multiplied by 2; caption "at the base level (1x)"',
                              'record_value': 'multiplier 2.0 (records above)', 'verdict': 'match' if has else 'mismatch',
                              'sources': [src(s1p, 'text')]})
        return out
    # draft 2 on (author decision 1 of 12 Dec): the S1 text states the base level (1x) without the x2 clause
    want = ('scaled to the base level of the case study (1$\\times$)',
            'The flexibility prices shown are the base prices of the case study (1$\\times$)')
    banned = ('multiplied by 2', 'divided by 2')
    found = {w: s1.count(w) for w in want}
    hit_b = {b: s1.count(b) for b in banned}
    READS[s1p] = sha(s1p)
    out['checks'].append({'id': 'S2data.s1_text', 'location': 's1.tex text (Sec. S1) and Fig. S2 caption',
                          'text_value': {'required phrases (count)': found, 'x2 wording (count)': hit_b},
                          'record_value': 'base level 1x = record multiplier 2.0 (records above); required phrases each '
                                          'present, no "multiplied by 2" / "divided by 2"',
                          'verdict': 'match' if (all(v >= 1 for v in found.values()) and not any(hit_b.values()))
                          else 'mismatch', 'sources': [src(s1p, 'text')]})
    # S1_market_base_profiles.csv: flexibility rows = (record multiplier of the base level) x (case-file value), every
    # row and hour, exactly; energy rows = the case-file values. Case file read directly (pandas.read_excel).
    import pandas as pd
    mult_src = E['n5_1x']
    m = mult_src['flex_mult']
    READS[MARKET_XLSX] = sha(MARKET_XLSX)
    case = {pr: pd.read_excel(MARKET_XLSX, sheet_name=sh) for pr, sh in (('energy', 'Energy'), ('flexibility', 'Flexibility'))}
    rows = list(csv.DictReader(io.StringIO(z8.read('S1_market_base_profiles.csv').decode())))
    st = {pr: {'rows': 0, 'cells': 0, 'exact': 0, 'max_abs_dev': 0.0, 'missing_in_case_file': 0} for pr in case}
    for r in rows:
        pr = r['price']
        df = case[pr]
        sel = df[(df['Season'] == r['season']) & (df['Scenario'].astype(int) == int(r['base_profile']))]
        st[pr]['rows'] += 1
        if len(sel) != 1:
            st[pr]['missing_in_case_file'] += 1
            continue
        f = m if pr == 'flexibility' else 1.0
        for h in range(24):
            a, b = float(r[f'h{h:02d}']), f * float(sel.iloc[0][h])
            st[pr]['cells'] += 1
            st[pr]['exact'] += int(a == b)
            st[pr]['max_abs_dev'] = max(st[pr]['max_abs_dev'], abs(a - b))
    for pr, x in st.items():
        n_case = len(case[pr])
        ok = (x['missing_in_case_file'] == 0 and x['exact'] == x['cells'] and x['rows'] == n_case and x['cells'] == 24 * n_case)
        out['checks'].append({'id': f'S1base.{pr}', 'location': f'S1_market_base_profiles.csv, {pr} rows',
                              'text_value': f'{x["rows"]} rows, {x["cells"]} hourly cells',
                              'record_value': (f'{m!r} x case-file value' if pr == 'flexibility' else 'case-file value')
                              + f'; exact equal {x["exact"]}/{x["cells"]}; max |dev| {x["max_abs_dev"]:.3g}; '
                                f'case-file rows {n_case}; missing {x["missing_in_case_file"]}',
                              'verdict': 'match' if ok else 'mismatch',
                              'sources': [src(V8ZIP_, 'S1_market_base_profiles.csv'),
                                          src(MARKET_XLSX, f"sheet {'Flexibility' if pr == 'flexibility' else 'Energy'}, "
                                                           'columns Season, Scenario, 0-23'),
                                          dict(mult_src['er_src'], key='/flex_price_multiplier')]})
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
    with open(CFG['locmap']) as f:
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


# ----------------------------------------------------------------------------------------------------------------
# Appendix C text and class words (extended scope)  -- filled below
# ----------------------------------------------------------------------------------------------------------------
CLASS_WORD_RULE = (
    'Paper rules (App. B, Numerical Acceptance and Comparison Criteria): a difference |dF| < R is indistinguishable; '
    'R <= |dF| <= R + 3 kEUR (the reporting band), or V > R/4, or A_x + A_y > R/2, or a physical limit not met, is '
    'unresolved; otherwise improvement (dF < 0) / worse (dF > 0); for the same plan under two settings, resolved iff '
    '|d| >= R + 3 kEUR, V <= R/4 and the limits are met. Scenario-set comparisons: |dF| and the stability term only '
    '(nu_x + nu_y <= R/4), with the same reporting band. Indistinguishable and unresolved are both reported as "not '
    'significant". The text class word is the first class word after the anchor in the same sentence (negated by '
    'neither / not / no / nor earlier in its clause). Compatibility: "not significant" <- indistinguishable or '
    'unresolved; "significant" <- improvement, worse or resolved; "unresolved" <- unresolved only; "indistinguishable" <- '
    'indistinguishable only; "resolved" <- resolved; "improvement" <- improvement; "worse" <- worse; "no improvement" '
    '<- no neighbour classified improvement in the search record. A statement attached to several comparisons must be '
    'compatible with every one. Verdicts: match / class-word mismatch. W-v8g (b5e6550): "undetermined" is not a class '
    'word of the paper\'s rules; a checked statement whose word is "undetermined" (the preferred converter rating and '
    'location) is recorded as "no class word (undetermined)" with its sentence when every comparison it is attached to '
    'is not significant (indistinguishable or unresolved), and as class-word mismatch otherwise.')
CLASS_RE = re.compile(r'(?i)\b(not\s+significant(?:ly)?|significant(?:ly)?|insignificant|indistinguishable|unresolved|'
                      r'resolved|improvements?|improves?|improved|worse|undetermined|not\s+determined)\b')
SENT_END = re.compile(r'\.(?=[\s}]|$)')
COMPAT = {'not significant': {'indistinguishable', 'unresolved'}, 'significant': {'improvement', 'worse', 'resolved'},
          'unresolved': {'unresolved'}, 'indistinguishable': {'indistinguishable'}, 'resolved': {'resolved'},
          'improvement': {'improvement'}, 'worse': {'worse'}, 'no improvement': {'no improvement'}}


def class_of(d, V=None, A_sum=None, gates_ok=None, kind='pair', nu_sum=None):
    """record class of a difference under the paper rules (see CLASS_WORD_RULE); None if a needed term is missing"""
    ad = abs(d)
    if ad < R_EUR:
        return 'indistinguishable'
    if ad <= R_EUR + BAND_EUR:
        return 'unresolved'
    if kind == 'sp':
        if nu_sum is None:
            return None
        return 'unresolved' if nu_sum > R_EUR / 4 else ('improvement' if d < 0 else 'worse')
    if V is None or gates_ok is None or (kind == 'pair' and A_sum is None):
        return None
    if V > R_EUR / 4 or not gates_ok or (kind == 'pair' and A_sum > R_EUR / 2):
        return 'unresolved'
    if kind == 'settings':
        return 'resolved'
    return 'improvement' if d < 0 else 'worse'


def parse_class_word(text, a, b):
    """first class word in text[a:b]; returns (normalised class, start, end, raw) or None"""
    m = CLASS_RE.search(text, a, b)
    if not m:
        return None
    raw = re.sub(r'\s+', ' ', m.group(1)).lower()
    sent_a = max(text.rfind('. ', 0, m.start()), text.rfind('\n', 0, m.start()), a - 1)
    clause = text[max(sent_a, text.rfind(',', 0, m.start()), text.rfind(';', 0, m.start())) + 1:m.start()]
    neg = re.search(r'\b(neither|not|no|nor)\b', clause, re.I) is not None
    if raw.startswith('not significant') or raw == 'insignificant':
        cls = 'not significant'
    elif raw.startswith('significant'):
        cls = 'not significant' if neg else 'significant'
    elif raw.startswith('improve'):
        cls = 'no improvement' if neg else 'improvement'
    elif raw in ('undetermined', 'not determined'):
        cls = 'undetermined'
    else:
        cls = raw
    return cls, m.start(), m.end(), m.group(1)


def ms_helpers(M, R, V, S, O):
    POS = (0, 1, 2, 3)

    def a(rid, iid, loc, anchor, k, rn, scale=1e3, sign=1.0, occ='unique', note=None, magnitude=False, nd=None):
        t = M.token_after(rid, anchor, k, occ)
        meta(iid, M, rid, anchor, occ)
        return add(O, M, rid, iid, loc, t, V(rn) if rn in R else None, S(rn) if rn in R else [], scale=scale,
                   sign=sign, note=note, magnitude=magnitude, nd=nd)

    def pct(rid, iid, loc, anchor, k, rn, occ='unique', note=None, nd=None):
        return a(rid, iid, loc, anchor, k, rn, scale=0.01, occ=occ, note=note, nd=nd)

    def claim(rid, iid, loc, anchor, text_value, holds, detail, srcs, rule, occ='unique', note=None, k=None):
        p, used = M.find_alt(rid, anchor, occ)
        span = (p, p + len(used))
        meta(iid, M, rid, anchor, occ)
        if k is not None:
            t = M.token_after(rid, anchor, k, occ)
            span = (t['start'], t['end'])
        return add_claim(O, M, rid, iid, loc, span, text_value, holds, detail, srcs, rule, note)

    def plan_desc(rid, iid, loc, anchor, ks, plan, occ='unique'):
        toks = [M.token_after(rid, anchor, k, occ) for k in ks]
        meta(iid, M, rid, anchor, occ)
        m = re.match(r'n(\d)_y(\d{4})_p([\d.]+)_e([\d.]+)', plan)
        exp = {m.group(1), m.group(2), m.group(3), m.group(4)}
        holds = all(any(Decimal(str(t['value'])) == Decimal(x) for x in exp) for t in toks)
        for t in toks[1:]:
            M.claimed.append((t['start'], t['end'], iid))
        return add_claim(O, M, rid, iid, loc, (toks[0]['start'], toks[0]['end']), ', '.join(t['raw'] for t in toks),
                         holds, {'plan_label': plan}, [src(f'{P56}/manuscript_tables_v5/tables.json', 'plan labels')],
                         'plan descriptor tokens equal the record plan label fields (node, year, MVA, MWh)')
    return (safe(a, O, M, POS), safe(pct, O, M, POS), safe(claim, O, M, POS), safe(plan_desc, O, M, POS))


# ----------------------------------------------------------------------------------------------------------------
# Appendix C text outside its tables (the tables are audited in audit_manuscript)
# ----------------------------------------------------------------------------------------------------------------
def audit_appendix_c(M, R, V, S, rec):
    O = f"manuscript@{CFG['ms_commit']}"
    a, pct, claim, plan_desc = ms_helpers(M, R, V, S, O)
    rid = 'appC'
    # C.1 text
    descriptor(M, rid, 'All four raise total planning cost at ', [0], 'price-level label 0.5x')
    neg8 = {k: V(k) for k in ('ns_n5_05', 'ns_n5p125_05', 'ns_n9_05', 'ns_n7_05', 'ns_n5_075', 'ns_n5p125_075',
                              'ns_n9_075', 'ns_n7_075')}
    claim(rid, 'MS.AC.C1.allneg', 'App. C (C.1 text): all four plans raise total planning cost at 0.5x and 0.75x',
          'All four raise total planning cost', 'raise cost (net saving < 0, 8 cells)', all(v < 0 for v in neg8.values()),
          neg8, S(*neg8), 'net saving < 0 for the four plans at record levels 1.0 and 1.5')
    # C.2 text
    a(rid, 'MS.AC.C2.ru_sp', 'App. C (C.2 text): reference-unit net saving under the scenario set',
      "The reference unit's net saving of ", 0, 'sp_ns_n7')
    a(rid, 'MS.AC.C2.d_sp', 'App. C (C.2 text): selected plan below the reference unit, scenario set',
      'The selected plan costs ', 0, 'sp_pair_n7_n5')
    a(rid, 'MS.AC.C2.d_ev', 'App. C (C.2 text): selected plan below the reference unit, expected profiles',
      'The selected plan costs ', 1, 'pair_n7_n5')
    claim(rid, 'MS.AC.C2.order', 'App. C (C.2 text): the two evaluations give the same ordering',
          'so the two evaluations give the same ordering', 'same ordering',
          V('sp_pair_n7_n5') > 0 and V('pair_n7_n5') > 0, {'sp': V('sp_pair_n7_n5'), 'ev': V('pair_n7_n5')},
          S('sp_pair_n7_n5', 'pair_n7_n5'), 'F(n7) - F(n5) > 0 under both models')
    # C.3 text
    descriptor(M, rid, 'Crediting the converter makes the ', [0], 'plan descriptor (1.25 MVA alternative)')
    a(rid, 'MS.AC.C3.v', 'App. C (C.3 text): 1.25 MVA less costly, convention (v), low end', 'less costly by ', 0,
      'tvpair_v', sign=-1)
    a(rid, 'MS.AC.C3.iv', 'App. C (C.3 text): 1.25 MVA less costly, convention (iv), high end', 'less costly by ', 1,
      'tvpair_iv', sign=-1)
    # C.4 text
    descriptor(M, rid, 'revalues the costs obtained at ', [0], 'discount-rate label 2%')
    descriptor(M, rid, "The reference unit's net saving is positive at ", [0, 1], 'discount-rate labels 0%, 2%')
    claim(rid, 'MS.AC.C4.pos', 'App. C (C.4 text): reference-unit net saving positive at 0 and 2%',
          "The reference unit's net saving is positive at ", 'positive at 0% and 2%',
          V('dr_ru_0') > 0 and V('ns_n7') > 0, {'0%': V('dr_ru_0'), '2%': V('ns_n7')}, S('dr_ru_0', 'ns_n7'),
          'net saving > 0 (0 %: fixed-operation repricing; 2 %: the evaluation)')
    pct(rid, 'MS.AC.C4.be', 'App. C (C.4 text): reference-unit break-even rate (fixed operation, a lower bound)',
        'with re-optimized operation is at least ', 0, 'dr_be_ru')
    descriptor(M, rid, 'The negative values at ', [0, 1], 'discount-rate labels 5%, 8%')
    claim(rid, 'MS.AC.C4.neg', 'App. C (C.4 text): reference-unit values negative at 5 and 8%',
          'The negative values at ', 'negative at 5% and 8%', V('dr_ru_5') < 0 and V('dr_ru_8') < 0,
          {'5%': V('dr_ru_5'), '8%': V('dr_ru_8')}, S('dr_ru_5', 'dr_ru_8'), 'fixed-operation net saving < 0')
    # C.5 text
    plan_desc(rid, 'MS.AC.C5.plan', 'App. C (C.5 text): reference unit (MVA, MWh, node, year)',
              'for the reference unit of ', [0, 1, 2, 3], 'n7_y2025_p0.25_e1')
    pct(rid, 'MS.AC.C5.cyc', 'App. C (C.5 text): cycling-only reduction of operating savings',
        'Cycling alone reduces operating savings by ', 0, 'ru_red_cyc')
    pct(rid, 'MS.AC.C5.cal', 'App. C (C.5 text): further reduction from calendar aging (share of no-aging value)',
        'Adding calendar aging reduces them by a further ', 0, 'ru_red_cal')
    pct(rid, 'MS.AC.C5.tot', 'App. C (C.5 text): combined reduction', 'for a combined reduction of ', 0, 'ru_red_total')
    a(rid, 'MS.AC.C5.v_none', 'App. C (C.5 text): operating savings without aging', 'for a combined reduction of ', 1,
      'ru_value_none')
    a(rid, 'MS.AC.C5.v_cc', 'App. C (C.5 text): operating savings with cycling and calendar aging',
      'for a combined reduction of ', 2, 'ru_value_cc')
    a(rid, 'MS.AC.C5.I', 'App. C (C.5 text): reference-unit investment cost', 'The unit recovers its investment cost of ',
      0, 'ru_I')
    nss = {k: V(f'ru_ns_{k}') for k in ('none', 'cyc', 'cc')}
    claim(rid, 'MS.AC.C5.recov', 'App. C (C.5 text): the unit recovers its investment cost in all three settings',
          'The unit recovers its investment cost', 'recovers (net saving > 0, three settings)',
          all(v > 0 for v in nss.values()), nss, S('ru_ns_none', 'ru_ns_cyc', 'ru_ns_cc'), 'net saving > 0 in each setting')
    a(rid, 'MS.AC.C5.ns_none', 'App. C (C.5 text): net saving without aging', 'with net savings falling from ', 0,
      'ru_ns_none')
    a(rid, 'MS.AC.C5.ns_cc', 'App. C (C.5 text): net saving with cycling and calendar aging',
      'with net savings falling from ', 1, 'ru_ns_cc')
    pct(rid, 'MS.AC.C5.ae', 'App. C (C.5 text): available energy average share of rated (C&C)',
        'available energy averages ', 0, 'ru_ae_cc')
    for j, (rn, yr) in enumerate((('ru_soc_lo_2025', '2025'), ('ru_soc_hi_2025', '2025'), ('ru_soc_lo_2035', '2035'),
                                  ('ru_soc_hi_2035', '2035'))):
        a(rid, f'MS.AC.C5.soc{j}', f'App. C (C.5 text): stored-energy limit {"lower" if j % 2 == 0 else "upper"} {yr} (MWh)',
          'the limits on stored energy narrow from ', [0, 1, 3, 4][j], rn, scale=1)
    descriptor(M, rid, 'the limits on stored energy narrow from ', [2, 5], 'period labels 2025, 2035')
    a(rid, 'MS.AC.C5.minsoh', 'App. C (C.5 text): minimum SoH', 'The minimum SoH of ', 0, 'min_soh', scale=1)
    claim(rid, 'MS.AC.C5.binds', 'App. C (C.5 text): the minimum SoH binds at the end of the 2035 period',
          'also binds at the end of the planning period represented by ', 'binds (SoH end 2035 = minimum)',
          abs(V('ru_soh_end_2035_cc') - V('min_soh')) < 1e-6,
          {'soh_end_2035': V('ru_soh_end_2035_cc'), 'min_soh': V('min_soh')}, S('ru_soh_end_2035_cc', 'min_soh'),
          '|SoH(end of 2035 period) - minimum SoH| < 1e-6', k=0)
    a(rid, 'MS.AC.C5.efc_cc', 'App. C (C.5 text): EFC/day, cycling and calendar aging', 'The unit averages ', 0,
      'ru_efc_cc', scale=1)
    a(rid, 'MS.AC.C5.efc_cyc', 'App. C (C.5 text): EFC/day, cycling only',
      'equivalent full cycles per day with both forms of aging, compared with ', 0, 'ru_efc_cyc', scale=1)
    a(rid, 'MS.AC.C5.efc_none', 'App. C (C.5 text): EFC/day, no aging',
      'equivalent full cycles per day with both forms of aging, compared with ', 1, 'ru_efc_none', scale=1)
    # figure captions (reference unit)
    descriptor(M, rid, 'on the four representative days for each of the ', [0, 1], 'period labels 2025, 2035')
    pct(rid, 'MS.AC.Fsoc.10', 'App. C Fig. (reference-unit stored energy) caption: lower line', 'Dashed lines mark ', 0,
        'ENERGY_STORAGE_MIN_ENERGY_STORED')
    pct(rid, 'MS.AC.Fsoc.90', 'App. C Fig. (reference-unit stored energy) caption: upper line', 'Dashed lines mark ', 1,
        'ENERGY_STORAGE_MAX_ENERGY_STORED')
    descriptor(M, rid, 'at installation and at the ends of the ', [0, 1, 2, 3, 4, 5], 'period labels')
    a(rid, 'MS.AC.Fsoh.min', 'App. C Fig. (reference-unit SoH) caption: minimum SoH',
      'The dash-dotted line marks the minimum SoH of ', 0, 'min_soh', scale=1)


# ----------------------------------------------------------------------------------------------------------------
# class words attached to comparisons
# ----------------------------------------------------------------------------------------------------------------
def audit_class_words(M, R, V, S, rec, ms_scope):
    O = f"manuscript@{CFG['ms_commit']} class words"
    E = rec['E']

    def gates(*ks):
        return all(E[k].get('gates_ok') for k in ks)

    def A(*ks):
        return sum(E[k]['A'] for k in ks)

    def cmp_pair(what, d, ka, kb, src_names, kind='pair'):
        ea, eb = E[ka], E[kb]
        Vv = vpair(ea, eb)
        cls = class_of(d, Vv, A(ka, kb), gates(ka, kb), kind=kind)
        return {'what': what, 'dF_or_d_eur': d, 'V': Vv, 'A_sum': A(ka, kb), 'gates_ok': gates(ka, kb),
                'record_class': cls, 'sources': S(*src_names) + [ea['terms_src'], eb['terms_src']]}

    def cmp_band(what, d, src_names):
        """differences within R + 3 kEUR: the class follows from |d| alone (V, A, limits cannot change it)"""
        cls = class_of(d)
        return {'what': what, 'dF_or_d_eur': d, 'record_class': cls, 'sources': S(*src_names),
                'note': 'class from |d| alone (|d| <= R + 3 kEUR)' if abs(d) <= R_EUR + BAND_EUR else
                        'terms needed and not attached'}

    c_n9 = cmp_pair('node 9 (1 MVA/4 MWh, 2030) - selected plan, 1x', V('pair_n9_n5'), 'n9_1x', 'n5_1x', ['pair_n9_n5'])
    c_rate = cmp_pair('1.25 MVA alternative - selected plan, 1x', V('pair_125_n5'), 'n5p125_1x', 'n5_1x', ['pair_125_n5'])
    c_15 = cmp_band('1.25 MVA alternative - selected plan, 1.5x', V('pair_125_n5_15'), ['pair_125_n5_15'])
    c_cred = cmp_pair('cycling aging only: operating cost with the credit in the objective - re-optimized without it '
                      '(E72 - E73)', V('opsave_C') - V('opsave_B'), 'pcB', 'pcC', ['opsave_B', 'opsave_C'],
                      kind='settings')
    # self-test on the known case, independent of the manuscript version audited: the 31667b4 sentence must be flagged,
    # the wording "is not significant" must pass
    CLASS_SELF_TEST.clear()
    for case, sent, want in (
            ('31667b4 l. ~1465 as written', 'With cycling aging only, removing it increases cycling and lowers terminal '
             'SoH, while the operating-cost difference remains unresolved.', 'class-word mismatch'),
            ('suggested wording (TASKS, for the author)', 'With cycling aging only, removing it increases cycling and '
             'lowers terminal SoH, while the operating-cost difference is not significant.', 'match')):
        pc_ = parse_class_word(sent, sent.index('lowers terminal SoH'), len(sent))
        got = ('match' if pc_ and c_cred['record_class'] in COMPAT.get(pc_[0], set()) else 'class-word mismatch')
        CLASS_SELF_TEST[case] = {'sentence': sent, 'text_class': pc_[0] if pc_ else None,
                                 'record_class': c_cred['record_class'], 'record_d_eur': c_cred['dF_or_d_eur'],
                                 'V': c_cred.get('V'), 'expected': want, 'got': got, 'ok': got == want}
    c_iv = cmp_band('1.25 MVA - selected, convention (iv)', V('tvpair_iv'), ['tvpair_iv'])
    c_v = cmp_band('1.25 MVA - selected, convention (v)', V('tvpair_v'), ['tvpair_v'])
    d_sp = -V('sp_ns_n7')
    c_sp_ru = {'what': 'reference unit - no storage, scenario set', 'dF_or_d_eur': d_sp, 'nu_sum': V('sp_nu_n7_x0'),
               'record_class': class_of(d_sp, kind='sp', nu_sum=V('sp_nu_n7_x0')),
               'sources': S('sp_ns_n7', 'sp_nu_n7_x0')}
    if 'V_n7_x0' in R:
        d_ev = -V('ns_n7')
        c_ev_ru = {'what': 'reference unit - no storage, expected profiles, 1x', 'dF_or_d_eur': d_ev, 'V': V('V_n7_x0'),
                   'A_sum': V('A_n7_x0'), 'gates_ok': V('gates_n7_x0'),
                   'record_class': class_of(d_ev, V('V_n7_x0'), V('A_n7_x0'), V('gates_n7_x0')),
                   'sources': S('ns_n7', 'V_n7_x0', 'A_n7_x0')}
    else:
        c_ev_ru = {'what': 'reference unit - no storage, expected profiles, 1x', 'record_class': None, 'sources': []}
    st = V('search_terms')
    c_noimp = {'what': 'search at the base prices (1x): neighbours of the final incumbent', 'record_class':
               'no improvement' if st.get('1x', {}).get('complete_poll_no_accepted_candidate') else 'improvement found',
               'record': st, 'sources': S('search_terms')}

    def cw(rid, iid, loc, anchor, comps, occ='unique', note=None):
        try:
            p, used = M.find_alt(rid, anchor, occ)
            ITEM_META[iid] = {'doc': M.name, 'anchor_used': used, 'sentence': sentence_of(M.text, p)}
            m = SENT_END.search(M.text, p + len(used))
            end = m.end() if m else M.regions[rid][1]
            pc = parse_class_word(M.text, p, end)
            if pc is None:
                raise KeyError(f'no class word after anchor {used!r} in its sentence')
        except ANCHOR_EXC as ex:
            anchor_missing(O, M, rid, iid, loc, anchor, ex)
            return
        cls, a_, b_, raw = pc
        CLASS_CLAIMED.append((M.name, a_, b_, iid))
        rcs = [c['record_class'] for c in comps]
        if any(r is None for r in rcs):
            verdict = 'no-source'
        elif cls == 'undetermined':     # W-v8g: no class word; consistent only with comparisons not significant
            verdict = ('no class word (undetermined)' if all(r in COMPAT['not significant'] for r in rcs)
                       else 'class-word mismatch')
        else:
            verdict = 'match' if all(r in COMPAT.get(cls, set()) for r in rcs) else 'class-word mismatch'
        ITEMS.append({'id': iid, 'object': O, 'region': rid, 'location': loc, 'line': M.line_of(a_),
                      'text_value': re.sub(r'\s+', ' ', raw), 'text_class': cls, 'record_value': comps,
                      'record_classes': rcs, 'sources': [s_ for c in comps for s_ in c['sources']],
                      'rounding_rule': 'class-word rule (rules.class_words)', 'verdict': verdict,
                      'sentence': sentence_of(M.text, a_), 'note': note})

    def listed(rid, anchor, reason, occ='unique'):
        try:
            p, used = M.find_alt(rid, anchor, occ)
            m = SENT_END.search(M.text, p + len(used))
            pc = parse_class_word(M.text, p, m.end() if m else M.regions[rid][1])
            if pc is None:
                raise KeyError(f'no class word after anchor {used!r}')
            CLASS_LISTED.append({'doc': M.name, 'region': rid, 'start': pc[1], 'end': pc[2], 'line': M.line_of(pc[1]),
                                 'word': pc[3], 'anchor': used, 'reason': reason})
        except ANCHOR_EXC as ex:
            DESCRIPTOR_MISSES.append({'doc': M.name, 'region': rid, 'anchor': anchor, 'reason': 'class word: ' + reason,
                                      'error': repr(ex)})

    rate_loc_note = ('one statement attached to two comparisons: the converter rating (1.25 MVA - selected, record '
                     'indistinguishable, |dF| < R) and the location (node 9 - selected, record unresolved, within 3 kEUR '
                     'of R); "unresolved" fits the location only (the rating difference is indistinguishable)')
    # Section 4
    listed('sec4', ('or exceeding it by less than the 3~k\\euro{} variation observed between repeated evaluations, are ',),
           'rule statement (definition of "not significant"), not a classified comparison')
    cw('sec4', 'CW.4.2.n9', '4.2: node-9 unit vs selected plan "not significant"', ('a difference of ',), [c_n9])
    cw('sec4', 'CW.4.2.rl', '4.2: converter rating and location "unresolved" (b5e6550: "undetermined")',
       ('The comparisons therefore leave both the converter rating and the location ',
        'The comparisons therefore leave the preferred converter rating and location '), [c_rate, c_n9],
       note=rate_loc_note)
    cw('sec4', 'CW.4.2.noimp', '4.2: "no improvement" among the evaluated neighbours at termination',
       ('At termination, ',), [c_noimp])
    cw('sec4', 'CW.4.3.credit', '4.3: cycling only, credit in vs out: operating-cost difference "unresolved" '
                                '(b5e6550: "is not significant")',
       ('lowers terminal SoH, while the operating-cost difference ',), [c_cred],
       note='E72 - E73 operating-cost difference (I equal) under the same-plan two-settings rule; the supplement S16 '
            'classes this pair "not significant (indistinguishable)"')
    cw('sec4', 'CW.4.4.15', '4.4: 1.5x, selected plan "not significantly" above the 1.25 MVA alternative',
       ('the highest among the four fixed plans evaluated at this level, although ',), [c_15])
    cw('sec4', 'CW.4.6.rl', '4.6: converter rating and location "unresolved" (b5e6550: "undetermined")',
       ('Its converter rating and location ', 'The preferred converter rating and location '), [c_rate, c_n9],
       note=rate_loc_note)
    # Conclusions
    cw('concl', 'CW.5.rl', '5: converter rating and location "unresolved" (b5e6550: "undetermined")',
       ('Its converter rating and location ', 'The preferred converter rating and location '), [c_rate, c_n9],
       note=rate_loc_note)
    # Appendix C text and tables
    cw('appC', 'CW.C.15', 'App. C (C.1 text): 1.5x, selected vs 1.25 MVA "again not significant" (again = also at 1x)',
       ('converter alternative is again ',), [c_15, c_rate])
    cw('appC', 'CW.C.sp_ru', 'App. C (C.2 text): reference unit under the scenario set "not significant"',
       ('under the scenario set is ',), [c_sp_ru])
    cw('appC', 'CW.C.ev_ru', 'App. C (C.2 text): reference unit with expected profiles "significant"',
       ('With expected profiles, the unit shows a ',), [c_ev_ru])
    cw('tabC2', 'CW.C2.fa', 'Table C.2 footnote a: reference unit, scenario set "Not significant"',
       ('$^{\\text{a}}$',), [c_sp_ru])
    cw('appC', 'CW.C.conv', 'App. C (C.3 text): converter credit, "neither difference is significant"',
       ('although neither difference is ',), [c_iv, c_v])
    listed('appC', ('For convention~(ii), only a fixed-dispatch range is available for the selected plan, and the rating '
                    'comparison remains ',),
           'no record class: the (ii) pair was not determined (fixed-dispatch range only; Table C.3 "---")')
    cw('tabC3', 'CW.C3.fb', 'Table C.3 footnote b: conventions (iv), (v) "Not significant"', ('$^{\\text{b}}$',),
       [c_iv, c_v])
    listed('tabC3', ('---: ',), 'table legend ("---": not determined), not a classified comparison')


def class_word_coverage(M, ms_scope):
    claimed = {(d, a) for d, a, b, i in CLASS_CLAIMED}
    listed_ = {(c['doc'], c['start']) for c in CLASS_LISTED}
    out, seen = [], set()
    for rid in ms_scope:
        s_, e_ = M.regions[rid]
        for m in CLASS_RE.finditer(M.text, s_, e_):
            if m.start() in seen:
                continue
            seen.add(m.start())
            st = 'checked' if (M.name, m.start()) in claimed else ('listed' if (M.name, m.start()) in listed_
                                                                     else 'unclaimed')
            ids = [i for d, a, b, i in CLASS_CLAIMED if a == m.start()]
            rs = [c['reason'] for c in CLASS_LISTED if c['start'] == m.start()]
            out.append({'doc': M.name, 'region': rid, 'line': M.line_of(m.start()), 'word': m.group(1), 'status': st,
                        'item': ids[0] if ids else None, 'reason': rs[0] if rs else None,
                        'context': M.text[max(0, m.start() - 80):m.end() + 40]})
    return out

if __name__ == '__main__':
    main()
