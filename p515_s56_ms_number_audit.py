"""P5.15 S56 -- MANUSCRIPT NUMBER AUDIT (zero solves, read-only on the manuscript).

Authority: the author's order relayed by the Planner (2026-12-03), task "manuscript number audit, zero solves, read-only
on the manuscript": check every number in the abstract, highlights, Results (Section 4), Conclusions and the Numerical
Record, and every number in the methods and appendices that states a setting or a measured value, against tables v4
and the committed records. Overleaf clone `manuscript/6a67305f25e8348fb71380c3/` at HEAD c4003d2 (verified, never
edited). Also: the base of the relative differences quoted at main.tex:2258.

WHAT THE SCRIPT DOES
  1. Verifies the manuscript clone is at the pinned HEAD and clean for the audited files, and records the sha256 of
     every audited manuscript file (and of the other .tex files in the clone, marked not audited).
  2. Extracts every numeric token, with its line and column, from the scoped line ranges (SECTIONS below), after
     stripping LaTeX comments. Tokens are: decimal numbers (thousands separators `\\,`, `{,}` or `,`; optional sign
     `+`, `-`, `−` directly before the digits), scientific forms `10^{-5}` and `2\\times10^{-7}`, alphanumeric solver
     identifiers (MA97, MA57), cardinal number words (one ... twelve, twice) and the placeholder `[X]`.
  3. Joins every token to the hand-built mapping `p515_s56_ms_number_audit_mapping.json` (one entry per token id;
     record definitions in `p515_s56_ms_number_audit_records.json`;
     each entry either EXCLUDES the token with a named category, or MAPS it to a record). A token without a mapping
     entry, or a mapping entry without a token, is a hard failure (nothing is written).
  4. Resolves each mapped record value from its committed source (JSON pointer into a JSON file, a JSONL row, an xlsx
     cell read with zipfile + xml.etree, a code-line regex, a case-file aggregate, or a formula over such operands --
     the formula text is stored in the mapping and in the output), and assigns a verdict by the rounding rule.
  5. Writes a NEW output directory (refuses when it exists): audit_table.csv, audit_table.md, mapping_resolved.json,
     manuscript_hashes.json, audit_summary.json (counts per verdict and section, exclusion counts, the relative-
     difference base computation, checks). A separate --manifest mode writes the sha256 manifest.

ROUNDING RULE (stated operationally)
  written value w with d decimals (d counted from the written token; integers d = 0; 10^{e} forms: 1 significant
  figure of the mantissa); record value v scaled to the written unit (v' = v * scale).
    match      : the record is the written value exactly (|v' - w| <= 1e-9 * max(1, |w|)), e.g. settings and counts;
    rounding   : round_half_up(|v'|, d) == |w| and sign(v') == sign(w) (half-up on the absolute value);
    mismatch   : neither (including a sign difference), or a bound comparison that fails;
    bound      : compare = "le"/"ge"/"gt"/"lt": the written value is a stated bound ("at most", "more than",
                 "at least"); verdict match when the bound holds, mismatch when it does not;
    string     : compare = "str": the written identifier equals the record string -> match;
    not in records: the mapping names no committed artefact holding the value (the entry says where it looked).
  The order names "rounding" for k EUR, % and h; this audit applies the same correct-rounding test to every unit and
  reports, separately, how many "rounding" rows are in units other than k EUR, % and h (so a stricter reading can be
  applied without re-running).

ZERO SOLVES: SolveProfileGuard(permitted=()) is installed before any other import and verified at 0; pickle.load and
pickle.loads are blocked. No production module is imported (gate_result_io is used only as the JSON writer).

Launch (attached, both streams captured):
  python -u p515_s56_ms_number_audit.py --out data/SRP1/Results/P515S56/ms_number_audit_v1 \\
      > data/SRP1/Results/P515S56/ms_number_audit_v1_stdout.log 2> data/SRP1/Results/P515S56/ms_number_audit_v1_stderr.log
  python -u p515_s56_ms_number_audit.py --manifest data/SRP1/Results/P515S56/ms_number_audit_v1 \\
      > data/SRP1/Results/P515S56/ms_number_audit_v1_manifest_stdout.log \\
      2> data/SRP1/Results/P515S56/ms_number_audit_v1_manifest_stderr.log
Exit: 0 every check holds; 3 a check failed (outputs written); 2 refused (nothing written).
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 manuscript number audit (never solves)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('ms number audit: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('ms number audit: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import decimal  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402
import zipfile  # noqa: E402

import gate_result_io  # noqa: E402

REPO = CODE_ROOT
MS_DIR = os.path.join(REPO, 'manuscript', '6a67305f25e8348fb71380c3')
MS_HEAD = 'c4003d29168977cf5c0c369cb0fd9f59ceec12e2'
MAPPING_PATH = os.path.join(REPO, 'p515_s56_ms_number_audit_mapping.json')
TABLES_V4 = 'data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json'

AUDITED_FILES = ('main.tex', 'highlights.tex')

# Scoped line ranges (1-based, inclusive). Delimited by the LaTeX structure of main.tex at c4003d2:
#   abstract = \begin{abstract} .. \end{abstract}; highlights = \begin{highlights} .. \end{highlights};
#   nomenclature = \section*{Nomenclature} .. line before \section{Introduction};
#   each numbered section from its \section line to the line before the next \section / \appendix;
#   Appendix A = \section{TSO--DSO Coordinated Operational Planning} .. line before the next \section;
#   Appendix B = \section{Planning-Search Settings and Evaluation Record} .. line before
#   \section*{Declaration of generative AI ...}. Policy 'all' = every number; 'settings' = every number that states a
#   setting or a measured value (others excluded with a named category in the mapping).
SECTIONS = (
    ('main.tex', 140, 157, 'Abstract', 'all'),
    ('main.tex', 169, 175, 'Highlights (main.tex)', 'all'),
    ('highlights.tex', 1, 17, 'Highlights (highlights.tex)', 'all'),
    ('main.tex', 198, 356, 'Nomenclature', 'settings'),
    ('main.tex', 357, 424, '1 Introduction', 'settings'),
    ('main.tex', 425, 1183, '2 Framework (methods)', 'settings'),
    ('main.tex', 1184, 1365, '3 Case Study', 'settings'),
    ('main.tex', 1366, 1749, '4 Results', 'all'),
    ('main.tex', 1750, 1786, '5 Conclusions', 'all'),
    ('main.tex', 1787, 2217, 'Appendix A (coordination)', 'settings'),
    ('main.tex', 2218, 2247, 'Appendix B.1 (search settings)', 'all'),
    ('main.tex', 2248, 2262, 'Appendix B.2 (Numerical Record)', 'all'),
)

NUMBER_WORDS = ('one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve',
                'twice')

# Spans whose numeric content is markup, a cross-reference or a file name (auto-excluded; category E1/E2).
MASK_PATTERNS = (
    ('E2_xref', r'\\(?:label|ref|eqref|cite|bibliography|bibliographystyle)\{[^}]*\}'),
    ('E2_xref', r'\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}'),
    ('E2_xref', r'(?:Section|Table|Figure)~?S\d+'),
    ('E1_markup', r'\\begin\{(?:tabular|tabularx)\}\{[^}]*\}'),
    ('E1_markup', r'\\setlength\{[^}]*\}\{[^}]*\}'),
    ('E1_markup', r'\\cmidrule(?:\([^)]*\))?\{[^}]*\}'),
    ('E1_markup', r'\\multicolumn\{\d+\}\{[^}]*\}'),
    ('E1_markup', r'\\Needspace\{[^}]*\}'),
    ('E1_markup', r'\\emergencystretch=\S+'),
    ('E1_markup', r'\[width=[^\]]*\]'),
    ('E1_markup', r'\{[0-9.]+\\(?:text|line)width\}'),
    ('E1_markup', r'\\documentclass\[[^\]]*\]'),
    ('E1_markup', r'\\usepackage\[[^\]]*\]\{[^}]*\}'),
    ('E1_markup', r'\\\\\[[^\]]*\]'),
)

SCI_RE = re.compile(r'(?:(\d+(?:\.\d+)?)\s*\\times\s*)?10\^\{(-?\d+)\}')
NUM_RE = re.compile(r'\d{1,3}(?:(?:\\,|\{,\}|,)\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?')
IDENT_RE = re.compile(r'\b(MA\d+|M2)\b')
VERSION_RE = re.compile(r'\d+\.\d+\.\d+')
WORD_RE = re.compile(r'\b(' + '|'.join(NUMBER_WORDS) + r')\b', re.IGNORECASE)
PLACEHOLDER_RE = re.compile(r'\[X\]')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def strip_comment(line):
    """Remove a LaTeX comment: from the first % not preceded by a backslash."""
    out = []
    i = 0
    while i < len(line):
        c = line[i]
        if c == '%' and (i == 0 or line[i - 1] != '\\'):
            break
        out.append(c)
        i += 1
    return ''.join(out)


def section_of(fname, lineno):
    for f, a, b, name, policy in SECTIONS:
        if f == fname and a <= lineno <= b:
            return name, policy
    return None, None


def _masked(spans, a, b):
    for cat, s, e in spans:
        if a >= s and b <= e:
            return cat
    return None


def extract_line(fname, lineno, raw):
    """Tokens of one line. Each token: id, file, line, col, text, kind, auto_exclude, context."""
    line = strip_comment(raw.rstrip('\n'))
    spans = []
    for cat, pat in MASK_PATTERNS:
        for m in re.finditer(pat, line):
            spans.append((cat, m.start(), m.end()))
    taken = []
    toks = []

    def add(a, b, text, kind, auto=None):
        for s, e in taken:
            if a < e and b > s:
                return
        taken.append((a, b))
        cat = _masked(spans, a, b)
        if cat is None and auto is not None:
            cat = auto
        ctx = line[max(0, a - 60):min(len(line), b + 60)].strip()
        toks.append({'id': f'{fname}:{lineno}:{a}', 'file': fname, 'line': lineno, 'col': a, 'text': text,
                     'kind': kind, 'auto_exclude': cat, 'context': ctx})

    for m in PLACEHOLDER_RE.finditer(line):
        add(m.start(), m.end(), m.group(0), 'placeholder')
    for m in SCI_RE.finditer(line):
        add(m.start(), m.end(), m.group(0), 'sci')
    for m in IDENT_RE.finditer(line):
        add(m.start(), m.end(), m.group(0), 'identifier')
    for m in VERSION_RE.finditer(line):
        add(m.start(), m.end(), m.group(0), 'version')
    for m in NUM_RE.finditer(line):
        a, b = m.start(), m.end()
        prev = line[a - 1] if a > 0 else ''
        nxt = line[b] if b < len(line) else ''
        # digits glued to letters/backslash/underscore are identifiers or markup, not quantities
        if prev.isalpha() or prev in '\\_':
            add(a, b, m.group(0), 'number', 'E4_identifier_or_index')
            continue
        if prev == '^' or (prev == '{' and a >= 2 and line[a - 2] in '_^'):
            add(a, b, m.group(0), 'number', 'E3_math_index')
            continue
        if nxt.isalpha() and nxt not in 'x' and not line[b:b + 2] in ('th',):
            # e.g. 12pt, 2em, 1in (markup units); a digit followed by '~' or space is a quantity
            if line[b:b + 2] in ('pt', 'em', 'in', 'mm', 'cm') or line[b:b + 3] in ('ext',):
                add(a, b, m.group(0), 'number', 'E1_markup')
                continue
        # sign directly before the digits (not part of an en dash '--')
        sa = a
        if a > 0 and line[a - 1] in '+-−':
            p2 = line[a - 2] if a >= 2 else ''
            if p2 not in '-+' and not p2.isdigit() and not p2.isalpha():
                sa = a - 1
        add(sa, b, line[sa:b], 'number')
    for m in WORD_RE.finditer(line):
        add(m.start(), m.end(), m.group(0), 'word')
    toks.sort(key=lambda t: t['col'])
    return toks


def extract_all():
    out = []
    for fname in AUDITED_FILES:
        path = os.path.join(MS_DIR, fname)
        with open(path, encoding='utf-8') as fh:
            lines = fh.readlines()
        for i, raw in enumerate(lines, start=1):
            sec, policy = section_of(fname, i)
            if sec is None:
                continue
            for t in extract_line(fname, i, raw):
                t['section'] = sec
                t['policy'] = policy
                out.append(t)
    return out


# ----------------------------------------------------------------------------------------------------------------
# Records
# ----------------------------------------------------------------------------------------------------------------
RECORDS_PATH = os.path.join(REPO, 'p515_s56_ms_number_audit_records.json')
WORD_VALUES = {w: i for i, w in enumerate(NUMBER_WORDS[:-1], start=1)}
WORD_VALUES['twice'] = 2
NON_STRICT_ROUNDING_UNITS = ('kEUR', 'pct', 'h')  # the units the order names for "rounding"

_FILE_CACHE = {}
SOURCES_READ = {}


def _abs(rel):
    return rel if os.path.isabs(rel) else os.path.join(REPO, rel)


def _note_source(rel):
    p = _abs(rel)
    if rel not in SOURCES_READ:
        SOURCES_READ[rel] = sha256_file(p)
    return SOURCES_READ[rel]


def load_json(rel):
    if rel not in _FILE_CACHE:
        with open(_abs(rel), encoding='utf-8') as fh:
            _FILE_CACHE[rel] = json.load(fh)
        _note_source(rel)
    return _FILE_CACHE[rel]


def json_pointer(doc, ptr):
    if ptr in ('', '/'):
        return doc
    cur = doc
    for part in ptr.lstrip('/').split('/'):
        part = part.replace('~1', '/').replace('~0', '~')
        if isinstance(cur, list):
            cur = cur[int(part)]
        else:
            cur = cur[part]
    return cur


def _num(x):
    if isinstance(x, str):
        try:
            return int(x)
        except ValueError:
            try:
                return float(x)
            except ValueError:
                return x
    return x


def apply_reduce(val, red):
    if not red:
        return val
    op, _, arg = red.partition(':')
    if op == 'len':
        return len(val)
    if op == 'keys':
        return sorted(_num(k) for k in val)
    if op == 'max_key':
        return max(_num(k) for k in val)
    if op == 'min_key':
        return min(_num(k) for k in val)
    if op == 'values_x100':
        return [round(v * 100, 10) for v in val]
    if op == 'field_list':
        return [x[arg] for x in val]
    if op == 'distinct_field':
        return sorted({x[arg] for x in val})
    if op == 'distinct_field_count':
        return len({x[arg] for x in val})
    if op == 'count_keys':
        return sum(1 for k in arg.split(',') if k in val)
    if op == 'count_prefix':
        field, _, prefix = arg.partition(':')
        return sum(1 for x in val if str(x[field]).startswith(prefix))
    if op == 'count_field_eq':
        field, _, want = arg.partition(':')
        items = val.values() if isinstance(val, dict) else val
        return sum(1 for x in items if str(x.get(field)) == want)
    if op == 'argmax':
        return _num(max(val, key=lambda k: val[k][arg]))
    if op == 'regex':
        m = re.search(arg, val)
        if not m:
            raise ValueError(f'regex {arg!r} found nothing in {val!r}')
        return _num(m.group(1)) if not VERSION_RE.fullmatch(m.group(1)) else m.group(1)
    if op == 'regex_key':
        for k in val:
            m = re.search(arg, k)
            if m:
                return _num(m.group(1))
        raise ValueError(f'regex_key {arg!r} matched no key')
    raise ValueError(f'unknown reduce {red!r}')


def xlsx_cell(rel, sheet_name, ref):
    _note_source(rel)
    ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
          'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
    with zipfile.ZipFile(_abs(rel)) as z:
        wb = ET.fromstring(z.read('xl/workbook.xml'))
        rid = None
        for s in wb.find('m:sheets', ns):
            if s.get('name') == sheet_name:
                rid = s.get('{%s}id' % ns['r'])
        if rid is None:
            raise KeyError(f'sheet {sheet_name!r} not in {rel}')
        rels = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        target = None
        for rr in rels:
            if rr.get('Id') == rid:
                target = rr.get('Target')
        target = target.lstrip('/')
        if not target.startswith('xl/'):
            target = 'xl/' + target
        shared = []
        if 'xl/sharedStrings.xml' in z.namelist():
            sst = ET.fromstring(z.read('xl/sharedStrings.xml'))
            for si in sst.findall('m:si', ns):
                shared.append(''.join(t.text or '' for t in si.iter('{%s}t' % ns['m'])))
        sh = ET.fromstring(z.read(target))
        for c in sh.iter('{%s}c' % ns['m']):
            if c.get('r') == ref:
                v = c.find('m:v', ns)
                if v is None:
                    return None
                if c.get('t') == 's':
                    return shared[int(v.text)]
                return _num(v.text)
    raise KeyError(f'cell {ref} not in {rel}:{sheet_name}')


def _case_json(case, year):
    return load_json(f'data/SRP1/{case}/{case}_{year}.json')


import ast  # noqa: E402

_ALLOWED_FUNCS = {'min': min, 'max': max, 'abs': abs}


def safe_eval(expr, env):
    tree = ast.parse(expr, mode='eval')

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.Name):
            return env[n.id]
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            ops = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.Div: lambda: a / b}
            return ops[type(n.op)]()
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _ALLOWED_FUNCS:
            return _ALLOWED_FUNCS[n.func.id](*[ev(a) for a in n.args])
        raise ValueError(f'formula element not allowed: {ast.dump(n)}')
    return ev(tree)


LABEL_RE = re.compile(r'^n(\d+)_y(\d{4})_p([0-9.]+)_e([0-9.]+)$')


class Resolver:
    def __init__(self, records):
        self.records = records
        self.v4 = load_json(TABLES_V4)
        self.cache = {}

    def get(self, rid):
        if rid in self.cache:
            return self.cache[rid]
        spec = self.records[rid]
        kind = spec['kind']
        prov = {'record_id': rid, 'kind': kind}
        for k in ('desc', 'instance'):
            if k in spec:
                prov[k] = spec[k]
        if kind == 'v4cell':
            cell = self.v4['cells'][spec['cell']]
            val = cell['value'] if 'field' not in spec else json_pointer(cell, spec['field'])
            prov.update({'path': TABLES_V4, 'sha256': SOURCES_READ[TABLES_V4],
                         'key_path': f"/cells/{spec['cell']}" + spec.get('field', '') +
                                     ('' if 'field' in spec else '/value'),
                         'v4_cell_kind': cell.get('kind'), 'v4_model': cell.get('model')})
            if cell.get('kind') == 'source':
                prov['v4_cell_source'] = cell.get('source')
            else:
                prov['v4_cell_formula'] = cell.get('formula')
                prov['v4_cell_operands'] = cell.get('operands')
            if 'field' in spec and 'bounds_source' in cell:
                prov['v4_cell_bounds_source'] = cell['bounds_source']
        elif kind == 'v4count':
            ids = [c for c in self.v4['cells'] if c.startswith(spec['prefix'])]
            val = len(ids)
            prov.update({'path': TABLES_V4, 'sha256': SOURCES_READ[TABLES_V4],
                         'key_path': f"count of /cells ids with prefix {spec['prefix']!r}", 'counted_ids': ids})
        elif kind == 'json':
            doc = load_json(spec['path'])
            raw = json_pointer(doc, spec['ptr'])
            val = apply_reduce(raw, spec.get('reduce'))
            if isinstance(val, str):
                val = _num(val)  # numeric strings (e.g. sysctl values) become numbers; identifiers stay strings
            prov.update({'path': spec['path'], 'sha256': SOURCES_READ[spec['path']], 'key_path': spec['ptr']})
            if spec.get('same_in'):
                others = {p: json_pointer(load_json(p), spec['ptr']) for p in spec['same_in']}
                if any(o != raw for o in others.values()):
                    raise ValueError(f'{rid}: values differ across files: {others}')
                prov['same_in'] = {p: SOURCES_READ[p] for p in spec['same_in']}
            if spec.get('reduce'):
                prov['reduce'] = spec['reduce']
        elif kind == 'jsonl':
            rel = spec['path']
            _note_source(rel)
            row = None
            with open(_abs(rel), encoding='utf-8') as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    d = json.loads(ln)
                    if all(d.get(k) == v for k, v in spec['match'].items()):
                        row = d
            if row is None:
                raise KeyError(f'{rel}: no row matching {spec["match"]}')
            val = apply_reduce(json_pointer(row, spec['ptr']), spec.get('reduce'))
            prov.update({'path': rel, 'sha256': SOURCES_READ[rel], 'key_path': f"row {spec['match']} {spec['ptr']}"})
            if spec.get('reduce'):
                prov['reduce'] = spec['reduce']
        elif kind == 'xlsx':
            vals = [xlsx_cell(p, spec['sheet'], spec['cell']) for p in spec['paths']]
            if len(set(vals)) != 1:
                raise ValueError(f'{rid}: xlsx values differ across files: {vals}')
            val = vals[0]
            prov.update({'path': spec['paths'], 'sha256': [SOURCES_READ[p] for p in spec['paths']],
                         'key_path': f"sheet {spec['sheet']!r} cell {spec['cell']}", 'all_files_equal': True})
        elif kind == 'code':
            _note_source(spec['path'])
            with open(_abs(spec['path']), encoding='utf-8') as fh:
                line = fh.readlines()[spec['line'] - 1]
            m = re.search(spec['regex'], line)
            if not m:
                raise ValueError(f'{rid}: regex not found on {spec["path"]}:{spec["line"]}: {line!r}')
            val = _num(m.group(1))
            prov.update({'path': spec['path'], 'sha256': SOURCES_READ[spec['path']],
                         'key_path': f"line {spec['line']}: {line.strip()}"})
        elif kind == 'res_capacity':
            d = _case_json(spec['case'], spec['year'])
            gens = [g for g in d['generators'] if g['type'] == spec['type'] and g.get('status', 1) == 1]
            val = sum(g['Pmax'] for g in gens)
            rel = f"data/SRP1/{spec['case']}/{spec['case']}_{spec['year']}.json"
            prov.update({'path': rel, 'sha256': SOURCES_READ[rel],
                         'key_path': f"sum of /generators[type={spec['type']}, status=1]/Pmax ({len(gens)} units, MW)"})
        elif kind == 'case_buses':
            counts = {c: len(_case_json(c, spec['year'])['nodes']) for c in spec['cases'] + spec.get('same_as', [])}
            val = sum(counts[c] for c in spec['cases'])
            if spec.get('same_as') and len({counts[c] for c in spec['cases'] + spec['same_as']}) != 1:
                raise ValueError(f'{rid}: bus counts differ: {counts}')
            rels = [f'data/SRP1/{c}/{c}_{spec["year"]}.json' for c in counts]
            prov.update({'path': rels, 'sha256': [SOURCES_READ[r] for r in rels],
                         'key_path': f'len(/nodes) per case: {counts}'})
        elif kind == 'case_ref_bus':
            buses = {c: sorted({g['bus'] for g in _case_json(c, spec['year'])['generators'] if g['type'] == 'REF'})
                     for c in spec['cases']}
            if len({tuple(b) for b in buses.values()}) != 1 or len(next(iter(buses.values()))) != 1:
                raise ValueError(f'{rid}: REF buses differ: {buses}')
            val = next(iter(buses.values()))[0]
            rels = [f'data/SRP1/{c}/{c}_{spec["year"]}.json' for c in spec['cases']]
            prov.update({'path': rels, 'sha256': [SOURCES_READ[r] for r in rels],
                         'key_path': f'/generators[type=REF]/bus per case: {buses}'})
        elif kind == 'case_fl':
            counts = {}
            for c in spec['cases']:
                for y in spec['years']:
                    d = _case_json(c, y)
                    fl = [ld for ld in d['loads'] if ld.get('fl_reg') == 1]
                    counts[f'{c}_{y}'] = (len(fl), min(ld['bus'] for ld in fl), len(d['nodes']))
            if len({v[0] for v in counts.values()}) != 1:
                raise ValueError(f'{rid}: flexible-load counts differ: {counts}')
            val = next(iter(counts.values()))[0]
            rels = [f'data/SRP1/{c}/{c}_{y}.json' for c in spec['cases'] for y in spec['years']]
            prov.update({'path': rels, 'sha256': [SOURCES_READ[r] for r in rels],
                         'key_path': 'count of /loads[fl_reg=1] per case-year (count, lowest bus, n_nodes): '
                                     + json.dumps(counts)})
        elif kind == 'formula':
            env = {}
            ops = {}
            for name, ref in spec['operands'].items():
                v, p = self.get(ref)
                env[name] = v
                ops[name] = {'record_id': ref, 'value': v}
            val = safe_eval(spec['expr'], env)
            prov.update({'formula': spec['expr'], 'operands': ops})
        elif kind == 'label_part':
            if 'ref' in spec:
                label, p = self.get(spec['ref'])
                prov['label_from'] = spec['ref']
            else:
                label = spec['label']
                if spec['evidence_cell'] not in self.v4['cells']:
                    raise KeyError(f'{rid}: evidence cell {spec["evidence_cell"]} not in tables v4')
                prov.update({'path': TABLES_V4, 'sha256': SOURCES_READ[TABLES_V4],
                             'key_path': f"/cells/{spec['evidence_cell']} (plan label)"})
            m = LABEL_RE.match(label)
            if not m:
                raise ValueError(f'{rid}: cannot parse plan label {label!r}')
            parts = {'node': int(m.group(1)), 'year': int(m.group(2)), 'p': float(m.group(3)), 'e': float(m.group(4))}
            val = parts[spec['part']]
            prov.update({'label': label, 'part': spec['part'],
                         'formula': f"plan label {label} -> {spec['part']} (n<node>_y<year>_p<MVA>_e<MWh>)"})
        elif kind == 'none':
            val = None
            prov['searched'] = spec['searched']
            if 'suggest_ref' in spec:
                sv, _ = self.get(spec['suggest_ref'])
                prov['nearest_recorded'] = {'record_id': spec['suggest_ref'], 'value': sv}
            if 'system_file' in spec:
                sf = spec['system_file']
                info = {'path': sf['path'], 'exists': os.path.exists(sf['path']), 'note': 'outside the repository; '
                        'read for information only, not a committed record'}
                if info['exists']:
                    with open(sf['path'], encoding='utf-8', errors='replace') as fh:
                        m = re.search(sf['regex'], fh.read())
                    info['value'] = m.group(1) if m else None
                prov['system_file'] = info
        else:
            raise ValueError(f'{rid}: unknown kind {kind}')
        self.cache[rid] = (val, prov)
        return val, prov


# ----------------------------------------------------------------------------------------------------------------
# Verdicts
# ----------------------------------------------------------------------------------------------------------------
D = decimal.Decimal


def parse_written(tok):
    """(Decimal value, quantum exponent) of the written token; quantum = the written precision as a power of 10."""
    text, kind = tok['text'], tok['kind']
    if kind == 'word':
        return D(WORD_VALUES[text.lower()]), 0
    if kind == 'sci':
        m = SCI_RE.fullmatch(text)
        mant, exp = m.group(1), int(m.group(2))
        if mant is None:
            return D(1).scaleb(exp), exp
        dmant = D(mant)
        dec = -dmant.as_tuple().exponent if '.' in mant else 0
        return dmant.scaleb(exp), exp - dec
    if kind == 'number':
        t = text.replace('\\,', '').replace('{,}', '').replace(',', '').replace('−', '-')
        dv = D(t)
        dec = len(t.split('.')[1]) if '.' in t else 0
        return dv, -dec
    return None, None


def _dec(x):
    return D(repr(float(x))) if not isinstance(x, int) else D(x)


def round_half_up(v, quantum_exp):
    return abs(v).quantize(D(1).scaleb(quantum_exp), rounding=decimal.ROUND_HALF_UP)


def num_verdict(w, qexp, v):
    """match / rounding / mismatch for one numeric record value v (Decimal, already scaled)."""
    if abs(v - w) <= D('1e-9') * max(D(1), abs(w)):
        return 'match', v
    r = round_half_up(v, qexp)
    sign_ok = (w == 0 and r == 0) or (v < 0) == (w < 0)
    if r == abs(w) and sign_ok:
        return 'rounding', (r if v >= 0 else -r)
    return 'mismatch', (r if v >= 0 else -r)


def verdict_for(tok, ent, val, prov):
    cmp = ent.get('compare', 'num')
    if prov['kind'] == 'none':
        return {'verdict': 'not in records', 'record_scaled': None, 'record_rounded': None}
    if cmp in ('str', 'str_ci'):
        a, b = tok['text'], str(val)
        ok = (a == b) if cmp == 'str' else (a.lower() == b.lower())
        return {'verdict': 'match' if ok else 'mismatch', 'record_scaled': str(val), 'record_rounded': None}
    w, qexp = parse_written(tok)
    scale = D(repr(ent['scale']))
    if cmp == 'in':
        cands = [_dec(x) * scale for x in val]
        shown = [f'{float(x):.10g}' for x in cands]
        best = None
        for c in cands:
            vd, rr = num_verdict(w, qexp, c)
            if vd == 'match':
                return {'verdict': 'match', 'record_scaled': shown, 'record_rounded': str(rr)}
            if vd == 'rounding' and best is None:
                best = rr
        return {'verdict': 'rounding' if best is not None else 'mismatch',
                'record_scaled': shown, 'record_rounded': str(best) if best is not None else None}
    v = _dec(val) * scale
    if cmp in ('lt', 'gt', 'le', 'ge'):
        ok = {'lt': w < v, 'gt': w > v, 'le': w <= v, 'ge': w >= v}[cmp]
        rr = round_half_up(v, qexp)
        return {'verdict': 'match' if ok else 'mismatch', 'record_scaled': f'{float(v):.10g}',
                'record_rounded': str(rr if v >= 0 else -rr), 'bound': f'written {cmp} record: {ok}'}
    vd, rr = num_verdict(w, qexp, v)
    return {'verdict': vd, 'record_scaled': f'{float(v):.10g}', 'record_rounded': str(rr)}


# ----------------------------------------------------------------------------------------------------------------
# Relative-difference base (main.tex:2258)
# ----------------------------------------------------------------------------------------------------------------
CALIB = 'data/SRP1/Results/P515S56/step4_calib_v2/calib_evaluation_20261130T082247.json'
ACCOUNTING = 'data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json'


def relative_base(res):
    c = load_json(CALIB)
    acc = load_json(ACCOUNTING)
    eA, _ = res.get('CENTRAL_EB_A')
    eB, _ = res.get('CENTRAL_EB_B')
    bA = c['instances']['A']['blocks']['2025|Winter']
    bB = c['instances']['B']['blocks']['2035|Summer']
    totA = sum(b['w_b_C_central_eur'] for b in c['instances']['A']['blocks'].values())
    totB = sum(b['w_b_C_central_eur'] for b in c['instances']['B']['blocks'].values())
    f1x, _ = res.get('F0_1X')
    cands = {
        'block_discounted_central_cost (w_b * C_central of the same block)': {
            'A': {'base': bA['w_b_C_central_eur'], 'key': '/instances/A/blocks/2025|Winter/w_b_C_central_eur'},
            'B': {'base': bB['w_b_C_central_eur'], 'key': '/instances/B/blocks/2035|Summer/w_b_C_central_eur'}},
        'per_day: (e_b / w_b) / (C_central per day = w_b_C_central_eur / w_b)': {
            'A': {'base': bA['w_b_C_central_eur'] / bA['w_b'], 'numerator': eA / bA['w_b'],
                  'key': 'w_b_C_central_eur / w_b'},
            'B': {'base': bB['w_b_C_central_eur'] / bB['w_b'], 'numerator': eB / bB['w_b'],
                  'key': 'w_b_C_central_eur / w_b'}},
        'instance_total_central (sum of w_b C_central over the instance blocks, incl. merged-only)': {
            'A': {'base': totA, 'key': 'sum /instances/A/blocks/*/w_b_C_central_eur'},
            'B': {'base': totB, 'key': 'sum /instances/B/blocks/*/w_b_C_central_eur'}},
        'full_horizon_F(x0)_EV_1x (tables v4 T1.F.1.0.x0)': {
            'A': {'base': f1x, 'key': 'tables v4 /cells/T1.F.1.0.x0/value'},
            'B': {'base': f1x, 'key': 'tables v4 /cells/T1.F.1.0.x0/value'}},
    }
    out = {'written': {'A': '2\\times10^{-7}', 'B': '2\\times10^{-6}'},
           'numerators': {'A': eA, 'B': eB, 'key': '/instances/{A,B}/blocks/<block>/decision/terminal/e_b',
                          'path': CALIB, 'sha256': SOURCES_READ[CALIB]},
           'candidates': {}}
    for name, d in cands.items():
        row = {}
        for inst in ('A', 'B'):
            num = d[inst].get('numerator', eA if inst == 'A' else eB)
            rel = num / d[inst]['base']
            w = D(2).scaleb(-7 if inst == 'A' else -6)
            row[inst] = {'base_eur': d[inst]['base'], 'base_key': d[inst]['key'], 'relative': rel,
                         'rounds_to_written': round_half_up(_dec(rel), -7 if inst == 'A' else -6) == w}
        row['both_round_to_written'] = row['A']['rounds_to_written'] and row['B']['rounds_to_written']
        out['candidates'][name] = row
    blocks = acc['item9_central']['calibration_v5']['blocks']
    out['cross_check_ms_accounting'] = {
        'path': ACCOUNTING, 'sha256': SOURCES_READ[ACCOUNTING],
        'A|2025|Winter/e_b_cap_rel': blocks['A|2025|Winter']['e_b_cap_rel'],
        'B|2035|Summer/e_b_cap_rel': blocks['B|2035|Summer']['e_b_cap_rel']}
    out['answer'] = ('relative to the central (centralized AC OPF) cost of the same block: e_b / (w_b C_central), the '
                     'block-weighted discounted central cost (equivalently, the per-day difference over the per-day '
                     'central cost C_central). Instance A = 2025|Winter (base 79,710,848.83 EUR), instance B = '
                     '2035|Summer (base 57,114,972.23 EUR).')
    return out


# ----------------------------------------------------------------------------------------------------------------
# Provenance of inputs, manuscript hashes, outputs
# ----------------------------------------------------------------------------------------------------------------
SCRIPT = os.path.relpath(os.path.abspath(__file__), REPO)
RESULTS_ROOT = 'data/SRP1/Results'


class Refused(Exception):
    pass


def log(msg):
    print(f'[{datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")}] {msg}', flush=True)


def git(*args, cwd=REPO):
    p = subprocess.run(['git', *args], cwd=cwd, capture_output=True, text=True)
    return p.returncode, p.stdout.strip()


def find_in_manifests(rel, digest):
    import glob
    for m in sorted(glob.glob(os.path.join(REPO, RESULTS_ROOT, '**', '*manifest*.json'), recursive=True)):
        try:
            with open(m, encoding='utf-8') as fh:
                txt = fh.read()
        except OSError:
            continue
        if rel in txt and digest in txt:
            return {'path': os.path.relpath(m, REPO), 'sha256': sha256_file(m)}
    return None


def input_status(rel, digest):
    info = {'sha256': digest}
    if os.path.isabs(rel):
        info.update({'git_tracked': False, 'equals_head_blob': False, 'manifest': None, 'outside_repo': True})
        return info
    rc, _ = git('ls-files', '--error-unmatch', rel)
    info['git_tracked'] = rc == 0
    if info['git_tracked']:
        _, bh = git('rev-parse', f'HEAD:{rel}')
        _, bw = git('hash-object', rel)
        info['equals_head_blob'] = bh == bw
        info['manifest'] = None
    else:
        info['equals_head_blob'] = False
        info['manifest'] = find_in_manifests(rel, digest)
    return info


def manuscript_state():
    rc, head = git('rev-parse', 'HEAD', cwd=MS_DIR)
    _, status = git('status', '--porcelain', cwd=MS_DIR)
    files = {}
    for n in sorted(os.listdir(MS_DIR)):
        if n.endswith('.tex'):
            files[n] = {'sha256': sha256_file(os.path.join(MS_DIR, n)), 'bytes': os.path.getsize(os.path.join(MS_DIR, n)),
                        'audited': n in AUDITED_FILES}
            _, bh = git('rev-parse', f'HEAD:{n}', cwd=MS_DIR)
            _, bw = git('hash-object', n, cwd=MS_DIR)
            files[n]['equals_head_blob'] = bh == bw
    return {'path': os.path.relpath(MS_DIR, REPO), 'head': head, 'pinned_head': MS_HEAD, 'head_ok': head == MS_HEAD,
            'status_porcelain': status.splitlines(), 'files': files,
            'audited_clean': all(files[f]['equals_head_blob'] for f in AUDITED_FILES)}


def fmt_val(x):
    if x is None:
        return ''
    if isinstance(x, list):
        return '[' + ', '.join(fmt_val(v) for v in x) + ']'
    if isinstance(x, float):
        return f'{x:.10g}'
    if isinstance(x, D):
        return f'{float(x):.10g}' if x == x else str(x)
    return str(x)


def source_text(prov):
    if prov['kind'] == 'formula':
        return 'formula: ' + prov['formula'] + ' with ' + ', '.join(f"{k}={o['record_id']}" for k, o in prov['operands'].items())
    if prov['kind'] == 'none':
        return 'searched: ' + prov['searched']
    if prov['kind'] == 'label_part' and 'label_from' in prov:
        return f"plan label of {prov['label_from']} [{prov['formula']}]"
    p = prov.get('path')
    if isinstance(p, list):
        p = p[0] + (f' (+{len(prov["path"]) - 1} more)' if len(prov['path']) > 1 else '')
    s = f"{p} {prov.get('key_path', '')}"
    if prov['kind'] == 'label_part':
        s += f" [{prov['formula']}]"
    if prov.get('reduce'):
        s += f" [reduce {prov['reduce']}]"
    return s


def run(out_rel):
    out_abs = os.path.join(REPO, out_rel)
    if os.path.exists(out_abs):
        raise Refused(f'output directory exists: {out_rel}')
    ms = manuscript_state()
    if not ms['head_ok']:
        raise Refused(f'manuscript clone HEAD {ms["head"]} != pinned {MS_HEAD}')
    if not ms['audited_clean']:
        raise Refused('an audited manuscript file differs from the clone HEAD blob')
    log(f'manuscript clone at {ms["head"][:7]}; audited files clean; porcelain {ms["status_porcelain"]}')

    toks = extract_all()
    with open(MAPPING_PATH, encoding='utf-8') as fh:
        mapping = json.load(fh)
    with open(RECORDS_PATH, encoding='utf-8') as fh:
        records = json.load(fh)['records']
    _note_source(os.path.relpath(MAPPING_PATH, REPO))
    _note_source(os.path.relpath(RECORDS_PATH, REPO))
    ents = {e['id']: e for e in mapping['entries']}
    tok_ids = {t['id'] for t in toks}
    unmapped = sorted(tok_ids - set(ents))
    orphans = sorted(set(ents) - tok_ids)
    text_diff = [t['id'] for t in toks if t['id'] in ents and ents[t['id']]['text'] != t['text']]
    bad = [i for i, e in ents.items() if not (('exclude' in e) ^ ('map' in e)) or e.get('exclude') == 'UNMAPPED'
           or ('map' in e and e['map'] not in records)]
    if unmapped or orphans or text_diff or bad:
        raise Refused(f'mapping does not join the tokens: unmapped {unmapped[:10]} orphans {orphans[:10]} '
                      f'text_diff {text_diff[:10]} bad {bad[:10]}')
    log(f'{len(toks)} tokens extracted; mapping joins exactly ({len(ents)} entries)')

    res = Resolver(records)
    rows = []
    for t in toks:
        e = ents[t['id']]
        row = {'id': t['id'], 'file': t['file'], 'line': t['line'], 'col': t['col'], 'section': t['section'],
               'policy': t['policy'], 'text': t['text'], 'kind': t['kind'], 'context': t['context'],
               'note': e.get('note', '')}
        if 'exclude' in e:
            row.update({'verdict': 'excluded', 'exclusion': e['exclude']})
        else:
            val, prov = res.get(e['map'])
            v = verdict_for(t, e, val, prov)
            w, _ = parse_written(t)
            row.update({'exclusion': '', 'record_id': e['map'], 'unit': e['unit'], 'scale': e['scale'],
                        'compare': e.get('compare', 'num'), 'written_value': None if w is None else str(w),
                        'record_value': val, 'record_scaled': v['record_scaled'],
                        'record_rounded': v['record_rounded'], 'verdict': v['verdict'], 'bound': v.get('bound', ''),
                        'source': source_text(prov), 'instance': prov.get('instance', ''), 'provenance': prov})
        rows.append(row)

    audited = [r for r in rows if r['verdict'] != 'excluded']
    verdicts = ('match', 'rounding', 'mismatch', 'not in records')
    by_verdict = {v: sum(1 for r in audited if r['verdict'] == v) for v in verdicts}
    sections = [s[3] for s in SECTIONS]
    by_section = {s: {v: sum(1 for r in audited if r['section'] == s and r['verdict'] == v) for v in verdicts}
                  for s in sections}
    excl = {}
    for r in rows:
        if r['verdict'] == 'excluded':
            excl.setdefault(r['exclusion'], {}).setdefault(r['section'], 0)
            excl[r['exclusion']][r['section']] += 1
    excl_tot = {k: sum(v.values()) for k, v in excl.items()}
    rounding_by_unit = {}
    for r in audited:
        if r['verdict'] == 'rounding':
            rounding_by_unit[r['unit']] = rounding_by_unit.get(r['unit'], 0) + 1
    rounding_other = sum(n for u, n in rounding_by_unit.items() if u not in NON_STRICT_ROUNDING_UNITS)
    rel = relative_base(res)

    inputs = {}
    for relp, dg in sorted(SOURCES_READ.items()):
        inputs[relp] = input_status(relp, dg)
    unrecorded = [k for k, v in inputs.items() if not (v.get('equals_head_blob') or v.get('manifest'))
                  and k not in (os.path.relpath(MAPPING_PATH, REPO), os.path.relpath(RECORDS_PATH, REPO))]
    failures = GUARD.verify(0)
    checks = {
        'manuscript_head_pinned': ms['head_ok'], 'manuscript_audited_files_clean': ms['audited_clean'],
        'mapping_joins_tokens_exactly': True, 'every_mapped_record_resolved': True,
        'guard_zero_solves': not failures, 'guard_failures': failures,
        'pickle_load_calls': PICKLE_COUNTS['load'] + PICKLE_COUNTS['loads'],
        'inputs_committed_or_manifested': not unrecorded, 'inputs_not_committed_or_manifested': unrecorded,
        'relative_base_unique': sum(1 for c in rel['candidates'].values() if c['both_round_to_written']) >= 1,
    }
    ok = checks['guard_zero_solves'] and checks['pickle_load_calls'] == 0 and not unrecorded

    os.makedirs(out_abs)
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    head = git('rev-parse', 'HEAD')[1]
    convention = ('Values in EUR are of total discounted cost at 2 % over the 15-year horizon. Tables v4 convention: '
                  'F = I + gross_operational_cost(K) - TV(K), K = 300, R = 10,000 EUR, reporting band 3 kEUR; Delta F '
                  'relative to x0 (no storage) unless stated. Benchmark rows (main.tex 1382-1421, 1760) are Q of the '
                  'SRP1 single-scenario instance at 1x (pre-S56 W101 configuration, report_v3), not comparable with F. '
                  'Appendix B.2 central-check differences are e_b = Q_b - w_b C_central (EUR of discounted cost of one '
                  'block) and, for the benchmark realization, EUR per day.')
    summary = {
        'schema': 'p515_s56_ms_number_audit_summary_v1', 'script': SCRIPT,
        'script_sha256': sha256_file(os.path.join(REPO, SCRIPT)), 'git_head': head, 'utc': started,
        'interpreter': sys.executable, 'objective_convention': convention,
        'manuscript': ms, 'sections': [{'file': f, 'lines': [a, b], 'name': n, 'policy': p}
                                       for f, a, b, n, p in SECTIONS],
        'section_delimiting': 'line ranges fixed from the LaTeX structure of main.tex at c4003d2 (see SECTIONS in the '
                              'script); the author\'s "Appendix C (Numerical Record)" is subsection B.2 '
                              '(\\label{app:results_record}, main.tex 2248-2262) of the LaTeX, which has appendices A and B only',
        'rounding_rule': 'half-up on the absolute value at the written precision (decimals of the written token; '
                         'n x 10^{e}: the units of 10^{e}); exact equality within 1e-9 relative = match',
        'n_tokens': len(rows), 'n_audited': len(audited), 'n_excluded': len(rows) - len(audited),
        'counts_by_verdict': by_verdict, 'counts_by_section': by_section,
        'exclusions_by_category': excl_tot, 'exclusions_by_category_and_section': excl,
        'exclusion_rules': mapping['exclusion_categories'],
        'rounding_by_unit': rounding_by_unit,
        'rounding_rows_in_units_other_than_kEUR_pct_h': rounding_other,
        'mismatches': [{k: r[k] for k in ('id', 'section', 'text', 'record_id', 'record_scaled', 'record_rounded',
                                           'unit', 'source', 'note', 'context')} for r in audited
                       if r['verdict'] == 'mismatch'],
        'not_in_records': [{k: (r[k] if k != 'provenance' else {kk: r[k].get(kk) for kk in
                                                              ('searched', 'nearest_recorded', 'system_file')})
                            for k in ('id', 'section', 'text', 'record_id', 'note', 'context', 'provenance')}
                           for r in audited if r['verdict'] == 'not in records'],
        'bound_rows': [{k: r[k] for k in ('id', 'text', 'record_id', 'record_scaled', 'compare', 'bound', 'note')}
                       for r in audited if r['compare'] in ('lt', 'gt', 'le', 'ge')],
        'relative_difference_base': rel,
        'inputs': inputs, 'checks': checks, 'ok': ok,
    }

    def wjson(name, obj):
        with open(os.path.join(out_abs, name), 'x', encoding='utf-8') as fh:
            gate_result_io.dump(obj, fh, indent=1, sort_keys=False)

    wjson('audit_summary.json', summary)
    wjson('manuscript_hashes.json', {'schema': 'p515_s56_ms_number_audit_manuscript_hashes_v1', **ms})
    wjson('mapping_resolved.json', {
        'schema': 'p515_s56_ms_number_audit_mapping_resolved_v1',
        'mapping': {'path': os.path.relpath(MAPPING_PATH, REPO), 'sha256': SOURCES_READ[os.path.relpath(MAPPING_PATH, REPO)]},
        'records': {'path': os.path.relpath(RECORDS_PATH, REPO), 'sha256': SOURCES_READ[os.path.relpath(RECORDS_PATH, REPO)]},
        'resolved_records': {rid: {'value': v, 'provenance': p} for rid, (v, p) in sorted(res.cache.items())},
        'rows': rows})

    cols = ['id', 'file', 'line', 'col', 'section', 'policy', 'text', 'written_value', 'verdict', 'exclusion',
            'record_id', 'unit', 'scale', 'compare', 'record_value', 'record_scaled', 'record_rounded', 'bound',
            'source', 'instance', 'note', 'context']
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=cols, extrasaction='ignore', lineterminator='\n')
    wr.writeheader()
    for r in rows:
        wr.writerow({c: fmt_val(r.get(c)) for c in cols})
    with open(os.path.join(out_abs, 'audit_table.csv'), 'x', encoding='utf-8') as fh:
        fh.write(buf.getvalue())

    def md_esc(s):
        return str(s).replace('|', '\\|').replace('\n', ' ')

    md = ['# Manuscript number audit (P5.15 S56) -- full table', '',
          f'Manuscript clone `{ms["path"]}` at `{ms["head"]}`; main.tex sha256 `{ms["files"]["main.tex"]["sha256"]}`, '
          f'highlights.tex sha256 `{ms["files"]["highlights.tex"]["sha256"]}`. Script `{SCRIPT}` sha256 '
          f'`{summary["script_sha256"]}`, repository HEAD `{head}`.', '',
          f'Objective convention: {convention}', '',
          'Verdicts: match = the record is the written value; rounding = the record rounds half-up to the written '
          'value at its written precision; mismatch = neither; not in records = no committed artefact holds the '
          'value. "Record (in written unit)" is the record value times the scale; "rounded" is that value rounded '
          'to the written precision.', '',
          '| Location | Section | As written | Record (in written unit) | Rounded | Verdict | Record id | Source | Note |',
          '|---|---|---|---|---|---|---|---|---|']
    for r in audited:
        md.append('| ' + ' | '.join(md_esc(x) for x in (
            f"{r['file']}:{r['line']}", r['section'], r['text'] + (f" {r['unit']}" if r['unit'] not in ('string',) else ''),
            fmt_val(r['record_scaled']) if not isinstance(r['record_scaled'], list) else ', '.join(r['record_scaled']),
            r['record_rounded'] or '', r['verdict'], r['record_id'], r['source'], r['note'])) + ' |')
    md += ['', '## Excluded tokens', '', '| Category | Rule | Count |', '|---|---|---|']
    for k, n in sorted(excl_tot.items()):
        md.append(f"| {k} | {md_esc(mapping['exclusion_categories'].get(k, ''))} | {n} |")
    md += ['', '| Location | Token | Category | Note |', '|---|---|---|---|']
    for r in rows:
        if r['verdict'] == 'excluded':
            md.append(f"| {r['file']}:{r['line']}:{r['col']} | {md_esc(r['text'])} | {r['exclusion']} | {md_esc(r['note'])} |")
    with open(os.path.join(out_abs, 'audit_table.md'), 'x', encoding='utf-8') as fh:
        fh.write('\n'.join(md) + '\n')

    log(f'verdicts {by_verdict}; excluded {excl_tot}; rounding by unit {rounding_by_unit} '
        f'(other than kEUR/pct/h: {rounding_other})')
    for r in audited:
        if r['verdict'] in ('mismatch', 'not in records'):
            log(f"  {r['verdict'].upper()}: {r['file']}:{r['line']} {r['text']!r} record {r['record_id']} = "
                f"{fmt_val(r['record_scaled'])} (rounded {r['record_rounded']})")
    for name, c in rel['candidates'].items():
        log(f"  base {name}: A {c['A']['relative']:.4e} B {c['B']['relative']:.4e} both-round {c['both_round_to_written']}")
    log(f'guard verify(0): {failures or "ok"}; pickle calls {checks["pickle_load_calls"]}; '
        f'inputs not committed/manifested: {unrecorded}')
    log(f'outputs -> {out_rel}; ok {ok}')
    return ok


def write_manifest(out_rel):
    out_abs = os.path.join(REPO, out_rel)
    target = out_abs.rstrip('/') + '_manifest_sha256.json'
    if os.path.exists(target):
        raise Refused(f'{os.path.relpath(target, REPO)} exists')
    with open(os.path.join(out_abs, 'audit_summary.json'), encoding='utf-8') as fh:
        summ = json.load(fh)
    files = {}
    for root, dirs, fs in os.walk(out_abs):
        dirs.sort()
        for n in sorted(fs):
            rel = os.path.relpath(os.path.join(root, n), REPO)
            files[rel] = {'sha256': sha256_file(os.path.join(REPO, rel)), 'bytes': os.path.getsize(os.path.join(REPO, rel))}
    for suf in ('_stdout.log', '_stderr.log'):
        rel = out_rel.rstrip('/') + suf
        if os.path.isfile(os.path.join(REPO, rel)):
            files[rel] = {'sha256': sha256_file(os.path.join(REPO, rel)), 'bytes': os.path.getsize(os.path.join(REPO, rel))}
    files[SCRIPT] = {'sha256': sha256_file(os.path.join(REPO, SCRIPT)), 'bytes': os.path.getsize(os.path.join(REPO, SCRIPT))}
    base = {}
    for rel, info in sorted(summ['inputs'].items()):
        now = sha256_file(_abs(rel))
        base[rel] = dict(info, sha256_now=now, unchanged=now == info['sha256'])
    ms_now = {n: sha256_file(os.path.join(MS_DIR, n)) for n in AUDITED_FILES}
    ms_ok = all(ms_now[n] == summ['manuscript']['files'][n]['sha256'] for n in AUDITED_FILES)
    ok = all(v['unchanged'] for v in base.values()) and files[SCRIPT]['sha256'] == summ['script_sha256'] and ms_ok
    obj = {'schema': 'p515_s56_ms_number_audit_manifest_v1',
           'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'git_head': git('rev-parse', 'HEAD')[1],
           'output_files': files, 'evidence_base_files': base,
           'manuscript_audited_files_sha256_now': ms_now, 'manuscript_unchanged': ms_ok,
           'evidence_base_unchanged_and_script_equal': ok,
           'note': 'output files, logs and the script are committed with this manifest; the evidence base is the set '
                   'of committed artefacts the audit read (sha256 at generation and now) and the manuscript files '
                   '(Overleaf clone, not committed here; sha256 recorded)'}
    with open(target, 'x', encoding='utf-8') as fh:
        gate_result_io.dump(obj, fh, indent=1, sort_keys=True)
    log(f'manifest -> {os.path.relpath(target, REPO)} {sha256_file(target)}; {len(files)} output files, '
        f'{len(base)} inputs; unchanged {ok}')
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=None, help='NEW output directory (repository-relative)')
    ap.add_argument('--manifest', default=None, help='write the sha256 manifest of an existing output dir and exit')
    a = ap.parse_args()
    try:
        if a.manifest:
            ok = write_manifest(a.manifest)
        elif a.out:
            ok = run(a.out)
        else:
            raise Refused('give --out or --manifest')
    except Refused as exc:
        log(f'REFUSED: {exc}')
        return 2
    return 0 if ok else 3


if __name__ == '__main__':
    sys.exit(main())
