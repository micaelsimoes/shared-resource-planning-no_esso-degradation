"""Locate printed values of Table S12 rows D1-D100 in the frozen manuscript (43f4a56), read only.

Usage: python -I value_search.py main.tex highlights.tex ms_numbering.csv out.csv
For each row, searches the regex tokens below (the value as rounded in the article's style)
in non-comment lines of main.tex and in highlights.tex, and tags each hit with the innermost
numbered location (table > subsection > section; abstract; highlights) from ms_numbering.csv.
Hits are candidates only; the semantic judgement is made by reading each hit.
"""
import csv, re, sys
src, hl, num, out = sys.argv[1:5]
L = open(src, encoding='utf-8').read().split('\n')
H = open(hl, encoding='utf-8').read().split('\n')
N = list(csv.DictReader(open(num)))
def where(i):
    tags = []
    for r in N:
        if r['kind'] == 'highlights_file': continue
        if int(r['start_line']) <= i <= int(r['end_line'] or 10**9):
            tags.append(r['number'] if r['kind'] not in ('abstract', 'highlights') else r['number'])
    # keep table/figure + innermost section
    t = [x for x in tags if x.startswith(('Table', 'Figure'))]
    s = [x for x in tags if not x.startswith(('Table', 'Figure'))]
    return ' / '.join(([s[-1]] if s else []) + t)
def v(x):  # number token with word boundaries, allowing \, thousands
    x = x.replace(',', r'\\,')
    return r'(?<![\d.])' + x.replace('.', r'\.') + r'(?![\d])'
T = {
 'D1': [v('182.4')], 'D2': [r'15\\%'], 'D3': [r'62\\%'], 'D4': [v('90.9')], 'D5': [v('12.2')],
 'D6': [v('808.3'), r'0\.7~GWh', r'& 0\.7 '], 'D7': [v('77.2')], 'D8': [v('22.8')], 'D9': [v('241.2')],
 'D10': [v('20.5')], 'D11': [v('1,122.6')], 'D12': [v('1,076.0')], 'D13': [v('51.1')], 'D14': [v('49.4')],
 'D15': [v('179.7')], 'D16': [v('131.8')], 'D17': [v('128.3')], 'D18': [r'79\\%'], 'D19': [r'(?<![\d.])19\\%', r'19~\\%'],
 'D20': [v('2.7')], 'D21': [v('12.8')], 'D22': [v('169.6')], 'D23': [v('403.1')], 'D24': [v('439.6')],
 'D25': [v('150.4')], 'D26': [v('82.9')], 'D27': [r'38\\%', r'62\\%'], 'D28': [v('1,174.9')], 'D29': [v('1,268.0')],
 'D30': [v('845.4')], 'D31': [v('902.4')], 'D32': [v('975.3')], 'D33': [v('230.6')], 'D34': [v('272.5')],
 'D35': [v('292.6')], 'D36': [v('229.5')], 'D37': [v('323.3')], 'D38': [v('132.6')], 'D39': [v('206.3')],
 'D40': [v('362.8')], 'D41': [v('529.5')], 'D42': [v('93.1'), r'(?<![\d.])7\\%'], 'D43': [v('98.9'), r'(?<![\d.])8\\%'],
 'D44': [r'21\\%', v('111.8'), v('21.9')], 'D45': [v('238.5')], 'D46': [v('49.6')], 'D47': [v('408.4'), r'doubles'],
 'D48': [v('163.0')], 'D49': [v('234.5')], 'D50': [v('390.1')], 'D51': [v('85.7')], 'D52': [v('22.7')],
 'D53': [v('44.2'), v('38.6'), v('60.8')], 'D54': [v('38.6')], 'D55': [v('47.9')], 'D56': [v('56.5')], 'D57': [v('60.8')],
 'D58': [v('407.2'), r'discernible'], 'D59': [v('83.3')], 'D60': [v('391.1')], 'D61': [r'11\\%'], 'D62': [v('782.6')],
 'D63': [v('280.6')], 'D64': [v('44.4')], 'D65': [v('284.5'), v('388.7')], 'D66': [v('338.1')], 'D67': [v('2.2')],
 'D68': [v('17.49')], 'D69': [v('16.7')], 'D70': [v('114.7')], 'D71': [v('0.13'), v('0.125'), v('0.12')],
 'D72': [v('254.3')], 'D73': [v('248.0')], 'D74': [v('78.7')], 'D75': [v('36.6')], 'D76': [v('61.5')], 'D77': [v('60.9')],
 'D78': [v('407.2')], 'D79': [v('391.1')], 'D80': [v('21.9')], 'D81': [v('83.3')], 'D82': [v('10.0')], 'D83': [v('160.6')],
 'D84': [v('153.0')], 'D85': [v('10.3')], 'D86': [v('9.5')], 'D87': [v('3.5')], 'D88': [v('3.5')], 'D89': [v('3.3')],
 'D90': [v('60.0')], 'D91': [v('23.8')], 'D92': [v('59.0')], 'D93': [v('273.8')], 'D94': [v('339.8')], 'D95': [v('429.7')],
 'D96': [r'(?<![\d.])10\\%'], 'D97': [r'(?<![\d.])11\\%'], 'D98': [v('111.8')], 'D99': [v('386.3')], 'D100': [v('68.4')],
}
rows = []
for d, pats in T.items():
    for p in pats:
        rx = re.compile(p)
        for i, l in enumerate(L, 1):
            if l.lstrip().startswith('%'): continue
            if rx.search(l): rows.append([d, p, 'main.tex', i, where(i), l.strip()[:160]])
        for i, l in enumerate(H, 1):
            if rx.search(l): rows.append([d, p, 'highlights.tex', i, 'Highlights', l.strip()[:160]])
with open(out, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['id', 'pattern', 'file', 'line', 'location', 'text'])
    w.writerows(rows)
for r in rows: print(r[0], r[2][:4], r[3], r[4], '::', r[5][:110], sep=' | ')
