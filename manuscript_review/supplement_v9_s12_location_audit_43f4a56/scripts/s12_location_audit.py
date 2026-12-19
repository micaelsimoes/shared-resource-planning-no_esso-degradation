"""W-v9c: semantic audit of the Table S12 'Related result' entries (D1-D100) against the frozen
manuscript at Overleaf 43f4a56.  Zero solves; read only apart from the output directory.

Usage:
  python -I s12_location_audit.py MAIN_TEX HIGHLIGHTS_TEX LOCATION_MAP_CSV S8_V8_CSV PROPOSAL_ZIP OUT_DIR

MAIN_TEX / HIGHLIGHTS_TEX : `git show 43f4a56:main.tex` / `:highlights.tex` (exported copies).
LOCATION_MAP_CSV          : S8_location_map.csv extracted from PROPOSAL_ZIP.
S8_V8_CSV                 : manuscript_review/supplement_v8/parts/results/csv/S8_pairwise_comparisons.csv.

The judgements (verdict, evidence, recommendation) are the auditor's, recorded in AUDIT below.
This script (a) checks the inputs' identity (zip sha256, main.tex/highlights.tex md5, v8_tex column
of the map == where_in_paper of the v8 CSV), (b) verifies that every quoted snippet occurs on the
cited line (whitespace-normalised), and (c) writes the two CSVs.  It refuses an existing OUT_DIR
only via the caller (the output directory is created by the caller after its own existence check).

Rules applied (stated in the report):
 * A token is supported if the place prints the value (possibly rounded), a quantity derived from it
   with other printed operands (percentage, complement), the direct sum it decomposes, or a statement
   (class/qualitative) that depends on it.
 * Section prose of a section already represented by a listed table of that section is covered by
   the table token (e.g. App. C prose next to Table C.5).
 * CORRECT-INCOMPLETE = a location that prints the value (or the only prose report of the result)
   lies in a section not represented by any token.  Passing mentions are listed in notes only.
 * Abstract, Highlights and Section 5 are recorded separately (summary_mentions); the proposal omits
   them for every row, which is treated as a policy choice, not as incompleteness.
"""
import csv, hashlib, os, re, sys

MAIN, HL, MAP, V8, ZIP, OUT = sys.argv[1:7]
ZIP_SHA = 'e34a0fb2e0fa95461b0f6d4acbec75c87b5db2982b313ec018951f1b64077e7e'
MAIN_MD5 = '10df71b4cdc0a9e33661220774637daa'
HL_MD5 = '40a58fe9bb17443a239b7fa227d65b26'
assert hashlib.sha256(open(ZIP, 'rb').read()).hexdigest() == ZIP_SHA, 'proposal zip hash'
assert hashlib.md5(open(MAIN, 'rb').read()).hexdigest() == MAIN_MD5, 'main.tex md5'
assert hashlib.md5(open(HL, 'rb').read()).hexdigest() == HL_MD5, 'highlights.tex md5'
L = open(MAIN, encoding='utf-8').read().split('\n')
H = open(HL, encoding='utf-8').read().split('\n')
norm = lambda s: re.sub(r'\s+', ' ', s).strip()

# (line, snippet[, tag]) ; line 'hN' = highlights.tex line N
A = {}
def a(i, verdict, ev, missing='', wrong='', rec=None, summ='', notes=''):
    A[i] = dict(verdict=verdict, ev=ev, missing=missing, wrong=wrong, rec=rec, summ=summ, notes=notes)

S_D1 = 'Abstract l.146 (182.4); Highlights (highlights.tex l.13, main.tex l.165) (182.4); 5 l.1668 (182.4)'
a('D1', 'CORRECT', [(1380, '& 182.4 & 179.7', 'Table 5'), (1394, 'reduces total planning costs by 182.4', '4.2'),
    (1460, '& 529.5 & 362.8 & 182.4', 'Table 6'), (1496, 'from 529.5 to 182.4', '4.3'), (1521, 'Base case} & 182.4', 'Table 7'),
    (1550, 'from 182.4 to 408.4', '4.4'), (2444, '& 182.4 & 408.4', 'Table C.1'), (2481, '& 182.4 & 163.0', 'Table C.2'),
    (2515, '& 182.4 & $+2.7$', 'Table C.3'), (2556, '2\\% & 182.4 & 21.9', 'Table C.4'),
    (146, 'reduces discounted planning costs by 182.4', 'Abstract'), ('h13', 'reduces discounted planning costs by 182.4', 'Highlights'),
    (1668, 'reducing total discounted planning costs by 182.4', '5')],
  summ=S_D1, notes='every listed table prints 182.4; class "reduces planning costs" = improvement')
a('D2', 'CORRECT', [(1477, 'reduces operating savings by 15\\% relative to operation without degradation', '4.3'),
    (1454, '& 1\\,268.0 & 1\\,174.9 & 1\\,076.0', 'Table 6 operands'),
    (1612, 'approximately doubles the reduction in operating savings', '4.6 passing'),
    (149, 'reduce operating savings by 15\\%', 'Abstract'), ('h16', 'reduces operating savings by 15\\%', 'Highlights'),
    (1675, 'reduced operating savings by 15\\%', '5')],
  summ='Abstract l.149 (15%); Highlights (highlights.tex l.16, main.tex l.168) (15%); 5 l.1675 (15%)',
  notes='15.14% -> 15%; class resolved, article states the reduction without qualifier (consistent); 4.6 l.1612 passing (ratio D2/D42)')
a('D3', 'CORRECT', [(1402, 'account for approximately 62\\% of the savings in flexibility procurement', '4.2'),
    (1598, 'the DSO at node~9 saves almost as much on flexibility procurement as the DSO at node~5', '4.6'),
    (147, 'The two distribution networks without storage account for 62\\% of the flexibility savings', 'Abstract'),
    ('h14', '62\\% of flexibility savings arise in the two distribution networks without storage', 'Highlights'),
    (1669, 'Approximately 62\\% of the savings in flexibility procurement', '5')],
  summ='Abstract l.147 (62%); Highlights (highlights.tex l.14, main.tex l.166) (62%); 5 l.1669 (62%)',
  notes='61.8% -> 62%; 4.6 l.1598-1599 is a statement depending on the network split')
S_COORD = '5 l.1666 statement only ("coordinated operation substantially reduced operating costs and renewable generation curtailment")'
a('D4', 'CORRECT', [(1338, '& 744.8 & 90.9 & 808.3', 'Table 4'), (1353, 'by 90.9~M\\euro{} (12.2\\%)', '4.1'),
    (1666, 'coordinated operation substantially reduced operating costs', '5')], summ=S_COORD)
a('D5', 'CORRECT', [(1353, '(12.2\\%)', '4.1'), (1338, '& 744.8 & 90.9', 'Table 4 operands')], summ=S_COORD,
  notes='Table 4 prints both operands (90.9/744.8 = 12.2%), not the percentage; v8 listed 5, which now has only the statement')
a('D6', 'CORRECT', [(1337, '& 653.9 & --- & 0.7', 'Table 4'), (1338, '& 808.3', 'Table 4'),
    (1353, 'almost all of the 808.3~GWh of renewable generation curtailment', '4.1'), (1353, 'reducing curtailment to 0.7~GWh', '4.1')],
  summ=S_COORD, notes='807.6 GWh itself not printed; both operands printed')
a('D7', 'CORRECT', [(1353, 'account for 77.2\\% and 22.8\\% of these savings', '4.1'), (1338, '& 90.9', 'Table 4 total')],
  notes='Table 4 has no network split; it prints only the total 90.9 M EUR that the TN/DN parts sum to (accepted as aggregate; weak). v8 had 4.1 only')
a('D8', 'CORRECT', [(1353, 'account for 77.2\\% and 22.8\\% of these savings', '4.1'), (1338, '& 90.9', 'Table 4 total')],
  notes='as D7: Table 4 prints only the total')
a('D9', 'CORRECT', [(1339, '& 895.0 & 241.2 & 983.0', 'Table 4')])
a('D10', 'WRONG', [(1354, 'increases the cost of coordinated operation by only 20.5~k\\euro{}', '4.1'),
    (1337, 'Coordinated operation & 653.9', 'Table 4 has only coordinated / independent / passive rows')],
  wrong='Table~4', rec='4.1',
  notes='Table 4 (l.1324-1350) has no row for coordinated operation with nonnegative DN imports and no 20.5 k EUR; token added by the proposal (v8: 4.1)')
a('D11', 'CORRECT', [(1377, '& 1\\,076.0 & 1\\,122.6', 'Table 5'), (1398, 'increases operating savings by 46.6~k\\euro{}', '4.2 (difference D11-D12)')])
a('D12', 'CORRECT', [(1377, '& 1\\,076.0 & 1\\,122.6', 'Table 5'), (1394, 'of the 1\\,076.0~k\\euro{} in operating savings', '4.2'),
    (1454, '& 1\\,076.0', 'Table 6')])
a('D13', 'WRONG', [(1378, '& 51.1 & 49.4', 'Table 5'), (1459, '& 206.3 & 132.6 & 51.1', 'Table 6'),
    (1496, 'without degradation to 51.1~k\\euro{}', '4.3'), (2479, '& 51.1 & 44.4', 'Table C.2')],
  wrong='4.4', rec='4.2, Table~5, 4.3, Tables~6, C.2',
  notes='4.4 (l.1504-1565) prints no 51.1 and has no statement about the selected plan\'s terminal credit (its residual-value sentence l.1558 is about conventions, D16/D49/D50); stale from v8. Proposal already dropped 4.4 from D30/D33')
a('D14', 'CORRECT', [(1378, '& 51.1 & 49.4', 'Table 5')])
a('D15', 'CORRECT', [(1380, '& 182.4 & 179.7', 'Table 5'), (2445, '& 179.7 & 407.2', 'Table C.1')])
a('D16', 'CORRECT', [(1381, '& 131.8 & 128.3', 'Table 5'), (1394, 'yields a net saving of 131.8', '4.2'),
    (1457, '& 323.3 & 229.5 & 131.8', 'Table 6'), (1477, 'from 323.3 to 131.8', '4.3'), (1530, 'No terminal credit} & 131.8', 'Table 7'),
    (1558, 'ranges from 131.8~k\\euro{} when residual value is disregarded', '4.4'), (2525, '& 131.8 & $+3.5$', 'Table C.3')],
  notes='v8 also listed 4.6 and 5; neither mentions the no-credit saving at 43f4a56')
a('D17', 'CORRECT', [(1381, '& 131.8 & 128.3', 'Table 5')])
a('D18', 'CORRECT-INCOMPLETE', [(1394, 'Approximately 79\\% of the 1\\,076.0~k\\euro{} in operating savings arise from reduced expenditure on demand flexibility', '4.2'),
    (1550, 'accounts for approximately 79\\% of operating savings', '4.4'), (1455, '& 975.3 & 902.4 & 845.4', 'Table 6 operand 845.4'),
    (147, 'Reduced flexibility procurement accounts for most operating savings', 'Abstract'),
    (1667, 'arose primarily from reduced expenditure on demand flexibility', '5')],
  missing='4.4 (l.1550 prints 79%)', rec='4.2, 4.4',
  summ='Abstract l.147 statement ("accounts for most operating savings"); 5 l.1667 statement ("arose primarily from reduced expenditure on demand flexibility")',
  notes='78.6% -> 79%; Table 6 also prints the operands 845.4 / 1,076.0 (optional token)')
a('D19', 'CORRECT', [(1394, 'reduces total planning costs by 182.4', '4.2 operand'), (1394, 'exceed the investment cost of 944.7~k\\euro{}', '4.2 operand'),
    (1376, 'Investment cost} & 944.7', 'Table 5 operand')],
  notes='19.3% itself is no longer printed (b5e6550 l.1357 "or 19\\% of the investment cost" removed); 4.2 prints both operands. Supporting comparison: see policy question on omitted values')
a('D20', 'CORRECT', [(1398, 'the resulting difference in net savings is only 2.7~k\\euro{}, below the comparison threshold', '4.2'),
    (1618, 'clearer than the choice between the locations and converter ratings examined', '4.6'), (2515, '& $+2.7$', 'Table C.3'),
    (2499, 'None of the reported differences is significant', 'App. C')],
  notes='class: "below the comparison threshold" / "not significant" = not significant (indistinguishable); v8 listed 5, which no longer mentions it')
a('D21', 'CORRECT', [(1398, 'The difference of 12.8~k\\euro{} between locations falls within the numerical margin around the comparison threshold', '4.2'),
    (1398, 'leaving the preferred location unresolved', '4.2'), (1618, 'clearer than the choice between the locations and converter ratings examined', '4.6')],
  notes='class "unresolved" = not significant (unresolved); operands 182.4 / 169.6 also in Table C.1; v8 listed 5, which no longer mentions it')
a('D22', 'CORRECT-INCOMPLETE', [(1398, 'installing the selected unit at node~9 yields a net saving of 169.6~k\\euro{}', '4.2'), (2446, '& 169.6 & 391.1', 'Table C.1')],
  missing='4.2 (l.1398 prints 169.6)', rec='4.2, Table~C.1', notes='v8 listed 4.2; the proposal dropped it')
for d, rowpat, comp in (('D23', 1455, 'DN 2030-2034 (403.1)'), ('D24', 1455, 'DN 2035-2039 (439.6)'),
                        ('D25', 1456, 'TN 2030-2034 (150.4)'), ('D26', 1456, 'TN 2035-2039 (82.9)')):
    tot = '& 975.3 & 902.4 & 845.4' if rowpat == 1455 else '& 292.6 & 272.5 & 230.6'
    tc2 = (2477, '& 845.4 & 782.6', 'Table C.2 horizon total') if rowpat == 1455 else (2478, '& 230.6 & 280.6', 'Table C.2 horizon total')
    a(d, 'WRONG', [(rowpat, tot, 'Table 6 horizon total'), tc2,
                   (1394, 'Approximately 79\\% of the 1\\,076.0~k\\euro{}', '4.2 aggregate only')],
      wrong='4.2', rec='Tables~6, C.2 (horizon totals)',
      notes=f'{comp}: no per-period cost value anywhere in 43f4a56 (b5e6550 l.1391 printed them in the section now 4.2); 4.2 now prints only the all-period, all-component aggregate (1,076.0; 79%); the per-component horizon totals are in Tables 6 and C.2. Wording for an omitted value is a Planner choice')
a('D27', 'CORRECT', [(1402, 'account for approximately 62\\% of the savings in flexibility procurement', '4.2 complement'),
    (1598, 'saves almost as much on flexibility procurement as the DSO at node~5', '4.6')],
  summ='complement (62%) in Abstract l.147, Highlights, 5 l.1669',
  notes='38.2% itself no longer printed (b5e6550 l.1393 "38\\%" removed); 4.2 prints the complement 62% (= 100 - 38.2, rounded); 4.6 l.1598-1599 statement')
for d, cell in (('D28', '& 1\\,174.9'), ('D29', '& 1\\,268.0'), ('D31', '& 902.4'), ('D32', '& 975.3'), ('D34', '& 272.5'),
                ('D35', '& 292.6'), ('D36', '& 229.5'), ('D38', '& 132.6'), ('D40', '& 362.8')):
    line = {'D28': 1454, 'D29': 1454, 'D31': 1455, 'D32': 1455, 'D34': 1456, 'D35': 1456, 'D36': 1457, 'D38': 1459, 'D40': 1460}[d]
    a(d, 'CORRECT', [(line, cell, 'Table 6')])
A['D29']['ev'].append((1477, 'reduces operating savings by 15\\%', '4.3 (depends)'))
a('D30', 'CORRECT', [(1455, '& 845.4', 'Table 6'), (2477, '& 845.4 & 782.6', 'Table C.2'),
    (1554, 'The reduction in avoided flexibility expenditure in the ADNs is partially offset', '4.4 passing')])
a('D33', 'CORRECT', [(1456, '& 230.6', 'Table 6'), (2478, '& 230.6 & 280.6', 'Table C.2'),
    (1554, 'partially offset by greater savings in TN generation costs', '4.4 passing')])
a('D37', 'CORRECT', [(1457, '& 323.3', 'Table 6'), (1477, 'from 323.3 to 131.8', '4.3'),
    (1614, 'even a moderate reduction in operating savings can substantially reduce the net economic benefit', '4.6 passing')],
  notes='v8 also listed 4.6 (passing statement only) and 5 (5 l.1677 cites 65.6%, which is D41/D1, not D37)')
a('D39', 'CORRECT', [(1459, '& 206.3', 'Table 6'), (1496, 'decreases from 206.3~k\\euro{} without degradation', '4.3')])
a('D41', 'CORRECT', [(1460, '& 529.5', 'Table 6'), (1496, 'from 529.5 to 182.4', '4.3'),
    (149, 'net savings by 65.6\\%', 'Abstract'), ('h16', 'net savings by 65.6\\%', 'Highlights'), (1677, 'decreased the net saving by 65.6\\%', '5')],
  summ='65.6% (derived from D41 and D1) in Abstract l.149, Highlights (highlights.tex l.16, main.tex l.168), 5 l.1677',
  notes='the 65.6% (and 4.3 l.1477 59%) have no D row of their own')
a('D42', 'CORRECT', [(1481, 'Considering cycling alone reduces these savings by 93.1~k\\euro{}', '4.3'), (1454, '& 1\\,268.0 & 1\\,174.9', 'Table 6 operands'),
    (1612, 'approximately doubles the reduction in operating savings observed when considering cycling alone', '4.6 passing'),
    (1676, 'cycling alone accounted for approximately half of this reduction', '5')],
  summ='5 l.1676 statement ("cycling alone accounted for approximately half of this reduction")',
  notes='7.3% no longer printed; 93.1 k EUR printed; class resolved, article unqualified (consistent)')
a('D43', 'CORRECT', [(1481, 'accounting for calendar aging leads to a further reduction of 98.9~k\\euro{}', '4.3'),
    (1481, 'cycling and calendar aging contribute almost equally', '4.3'), (1676, 'cycling alone accounted for approximately half', '5')],
  summ='5 l.1676 statement', notes='7.8% no longer printed; 98.9 k EUR printed')
a('D44', 'CORRECT', [(1500, 'reducing operating savings by 21\\% relative to operation without degradation', '4.3'),
    (2571, 'a 21\\% reduction in operating savings due to cycling and calendar aging', 'App. C prose'),
    (2591, 'No aging & 429.7', 'Table C.5'), (2593, 'Cycling and calendar aging & 339.8', 'Table C.5')],
  notes='20.9% -> 21%; the reference unit has no terminal credit (l.2572), so value = operating savings; App. C prose l.2571 also prints 21% (covered by Table C.5 under the stated rule; "4.3, App.~C, Table~C.5" is the fuller form). v8 listed 5, which no longer mentions the reference unit')
a('D45', 'CORRECT', [(1524, '0.5 times the base prices} & $-238.5$', 'Table 7'), (1550, 'would increase total planning costs by 238.5', '4.4'),
    (2444, '& $-238.5$', 'Table C.1')], notes='class worse = "increase total planning costs"')
a('D46', 'CORRECT', [(1525, '& $-49.6$', 'Table 7'), (1550, 'none of the four investment configurations examined recovers its investment cost', '4.4'),
    (2444, '& $-49.6$', 'Table C.1')])
a('D47', 'CORRECT', [(1526, '& 408.4', 'Table 7'), (1550, 'more than doubles the net saving of the selected investment, from 182.4 to 408.4', '4.4'),
    (2444, '& 408.4', 'Table C.1')], notes='v8 listed 4.6 (passing, l.1607) and 5 (no longer mentions 1.5x)')
a('D48', 'CORRECT', [(1528, 'Nine joint scenarios} & 163.0', 'Table 7'), (1554, 'from 182.4 to 163.0', '4.4'), (2481, '& 163.0', 'Table C.2')],
  notes='v8 listed 5, which no longer mentions the scenario set')
a('D49', 'CORRECT', [(1531, '& 234.5 to 390.1', 'Table 7'), (1558, 'remains economically attractive under all conventions examined', '4.4'),
    (2521, '& 234.5 & $-10.3$', 'Table C.3')])
a('D50', 'CORRECT', [(1531, '& 234.5 to 390.1', 'Table 7'), (1558, 'to 390.1~k\\euro{} when the converter is credited', '4.4'),
    (2523, '& 390.1 & $-9.5$', 'Table C.3')])
a('D51', 'CORRECT', [(1534, '& 85.7', 'Table 7'), (1562, 'decreases to 85.7~k\\euro{} at 5\\%', '4.4'), (2557, '5\\% & 85.7', 'Table C.4')])
a('D52', 'CORRECT', [(1535, '& 22.7', 'Table 7'), (1562, '22.7~k\\euro{} at 8\\%', '4.4'),
    (2540, 'the selected plan still yields a net saving of 22.7', 'App. C prose'), (2558, '8\\% & 22.7', 'Table C.4')],
  notes='App. C prose l.2540 also prints 22.7 (covered by Table C.4)')
S_HALF = 'Abstract l.148, Highlights (highlights.tex l.15, main.tex l.167), 5 l.1670: "no storage" selected at half prices (statement)'
for d, v in (('D53', '44.2'), ('D54', '38.6'), ('D55', '47.9'), ('D56', '56.5'), ('D57', '60.8')):
    a(d, 'CORRECT', [(1579, 'none of the neighboring configurations satisfied the criteria for improvement', '4.5'),
                     (2342, 'Of its 18~neighbors, 15 had been classified as worse during screening and three remained unresolved', 'B.1'),
                     (1550, 'no storage is selected', '4.4'), (148, 'the search selects no storage', 'Abstract')],
      summ=S_HALF,
      notes=f'article prints no individual value ({v}) and no range (b5e6550 l.1521 "38.6 to 60.8" removed); it states the search outcome only (4.4, 4.5, B.1). Operands are in S7 (E1, E4-E8; proposal s7.tex "the five neighbors closest to an improvement, re-evaluated"). Class worse consistent with "none ... satisfied the criteria for improvement"')
a('D58', 'CORRECT-INCOMPLETE', [(1550, 'increasing the converter rating to 1.25~MVA still offers no discernible economic advantage', '4.4'),
    (2445, '& 407.2', 'Table C.1'), (2444, '& 408.4', 'Table C.1')],
  missing='4.4 (l.1550: the only prose report of this comparison, with its class wording)', rec='4.4, Table~C.1',
  notes='+1.19 k EUR not printed; operands 407.2 / 408.4 in Table C.1; "no discernible economic advantage" = not significant (indistinguishable). v8 listed 4.4')
a('D59', 'CORRECT', [(2447, '& 83.3', 'Table C.1'), (2425, 'yields the smallest net saving at and above the base prices', 'App. C prose')])
a('D60', 'CORRECT', [(2446, '& 391.1', 'Table C.1'), (2444, '& 408.4', 'Table C.1')], notes='no prose; class worse not contradicted')
a('D61', 'CORRECT-INCOMPLETE', [(1554, 'reduces the estimated net saving by 11\\%, from 182.4 to 163.0', '4.4'), (2481, '& 182.4 & 163.0', 'Table C.2 operands')],
  missing='4.4 (l.1554 prints 11%)', rec='4.4, Table~C.2',
  notes='10.6% -> 11% printed only in 4.4; Table C.2 (and Table 7) print the operands. v8 listed 4.4; the proposal dropped it')
a('D62', 'CORRECT', [(2477, '& 845.4 & 782.6', 'Table C.2'), (1554, 'The reduction in avoided flexibility expenditure in the ADNs', '4.4 passing')],
  notes='4.4 l.1554 qualitative statement (optional token)')
a('D63', 'CORRECT', [(2478, '& 230.6 & 280.6', 'Table C.2'), (1554, 'greater savings in TN generation costs', '4.4 passing')],
  notes='4.4 l.1554 qualitative statement (optional token)')
a('D64', 'CORRECT', [(2479, '& 51.1 & 44.4', 'Table C.2')])
a('D65', 'CORRECT', [(2517, '& $284.5^{\\text{a}}$ & ---', 'Table C.3'), (2532, 'The operating schedule obtained under convention~(i) is retained for convention~(ii)', 'Table C.3 note'),
    (1542, 'One convention is evaluated with fixed dispatch', 'Table 7 note (passing)')],
  notes='Table 7 range "234.5 to 390.1" includes it and its note refers to it (passing)')
a('D66', 'CORRECT', [(2519, '& 338.1 & $+3.5$', 'Table C.3')])
a('D67', 'CORRECT', [(2254, 'gave differences of at most 2.2~k\\euro{} between plans', 'A.5')])
a('D68', 'CORRECT', [(2192, 'determined $\\varepsilon^{\\text{F}}=17.49$~k\\euro{}', 'A.5')])
a('D69', 'CORRECT', [(2369, 'the corresponding differences were 16.7 and 114.7~\\euro{}', 'B.2'),
    (1586, '0.04~\\euro{} and 0.31~\\euro{}', '4.5 per day'), (1587, '$2.10\\times10^{-7}$', '4.5 relative'),
    (2394, '& $+0.037$ & $+2.10\\times10^{-7}$', 'Table B.1')],
  notes='4.5 and Table B.1 print the same comparison per representative day (0.037 -> 0.04) and its relative value 2.10e-7 (= D69 relative 2.096e-7); B.2 prints 16.7')
a('D70', 'CORRECT', [(2369, 'the corresponding differences were 16.7 and 114.7~\\euro{}', 'B.2'),
    (1586, '0.04~\\euro{} and 0.31~\\euro{}', '4.5 per day'), (1587, '$2.01\\times10^{-6}$', '4.5 relative'),
    (2395, '& $+0.307$ & $+2.01\\times10^{-6}$', 'Table B.1')])
a('D71', 'CORRECT', [(1585, 'never exceeded 0.13~\\euro{}', '4.5'), (2388, '& $-0.125$', 'Table B.1')],
  notes='0.12454 EUR: Table B.1 -0.125 (coordinated - centralized); 4.5 bound 0.13 holds. The v8 CSV note per_day_eur has the opposite sign on every day (Spring +0.1245 vs Table B.1 -0.125) - see Worker item 2 on the archived sign')
S_C1 = (2424, 'none of the four plans recovers its investment cost', 'App. C prose')
a('D72', 'CORRECT', [(2445, '& $-254.3$', 'Table C.1'), S_C1])
a('D73', 'CORRECT', [(2446, '& $-248.0$', 'Table C.1'), S_C1])
a('D74', 'CORRECT', [(2447, '& $-78.7$', 'Table C.1'), S_C1, (2425, 'entails the lowest additional cost at both price levels', 'App. C prose')])
a('D75', 'CORRECT', [(2447, '& $-36.6$', 'Table C.1'), S_C1, (2425, 'entails the lowest additional cost at both price levels', 'App. C prose')])
a('D76', 'CORRECT', [(2445, '& $-61.5$', 'Table C.1'), S_C1])
a('D77', 'CORRECT', [(2446, '& $-60.9$', 'Table C.1'), S_C1])
a('D78', 'CORRECT', [(2445, '& 407.2', 'Table C.1')])
a('D79', 'CORRECT', [(2446, '& 391.1', 'Table C.1')])
a('D80', 'CORRECT', [(2447, '& 21.9 & 83.3', 'Table C.1'), (2462, 'falls from 21.9 to 10.0', 'App. C prose'), (2484, '& 21.9 & $10.0^{\\text{a}}$', 'Table C.2'),
    (2556, '& 21.9', 'Table C.4'), (2593, '& 339.8 & 21.9', 'Table C.5')])
a('D81', 'CORRECT', [(2447, '& 83.3', 'Table C.1')])
a('D82', 'CORRECT', [(2462, 'falls from 21.9 to 10.0', 'App. C prose'), (2463, 'is unresolved under the criteria', 'App. C prose'),
    (2484, '$10.0^{\\text{a}}$', 'Table C.2'), (2491, 'Not significant.', 'Table C.2 note')],
  notes='class wording "unresolved" / "Not significant" = not significant (unresolved)')
for d in ('D83', 'D84'):
    a(d, 'CORRECT', [(2461, 'The selected plan yields a larger net saving than the reference unit under both representations of operational uncertainty', 'App. C prose'),
                     (2481, '& 182.4 & 163.0', 'Table C.2 operand'), (2484, '& 21.9 & $10.0^{\\text{a}}$', 'Table C.2 operand')],
      notes=('160.6' if d == 'D83' else '153.0') + ' no longer printed (b5e6550 l.2292 removed); App. C l.2461 states the ordering (class worse consistent) and cites Table C.2, which prints the operands ("App.~C, Table~C.2" would make them identifiable)')
a('D85', 'CORRECT', [(2521, '& $-10.3$', 'Table C.3'), (2498, 'changes sign when the converter is assigned a residual value', 'App. C prose'),
    (2499, 'None of the reported differences is significant', 'App. C prose')])
a('D86', 'CORRECT', [(2523, '& $-9.5$', 'Table C.3'), (2498, 'changes sign when the converter is assigned a residual value', 'App. C prose'),
    (2499, 'None of the reported differences is significant', 'App. C prose')])
a('D87', 'CORRECT', [(2519, '& $+3.5$', 'Table C.3'), (2499, 'None of the reported differences is significant', 'App. C prose')],
  notes='App. C l.2499 applies to every Table C.3 difference; listed for D85/D86 but not D87/D88 (style only)')
a('D88', 'CORRECT', [(2525, '& 131.8 & $+3.5$', 'Table C.3'), (2499, 'None of the reported differences is significant', 'App. C prose'),
    (1381, '& 131.8 & 128.3', 'Table 5 operands')], notes='Table 5 prints the operands 131.8 / 128.3 (optional token)')
a('D89', 'CORRECT', [(2541, 'the net saving falls to zero at approximately 3.3\\%', 'App. C prose'),
    (2542, 'Re-optimizing operation at higher discount rates could improve the saving for this unit', 'App. C prose')])
a('D90', 'CORRECT', [(2555, '& 60.0', 'Table C.4'), (2541, 'For the reference unit, the net saving falls to zero', 'App. C prose')])
a('D91', 'CORRECT', [(2557, '& $-23.8$', 'Table C.4'), (2547, 'with operation fixed at the 2\\% evaluations', 'Table C.4 caption'),
    (2542, 'Re-optimizing operation at higher discount rates could improve the saving for this unit', 'App. C prose')],
  notes='class "not established (fixed operation)" consistent with the conditional wording')
a('D92', 'CORRECT', [(2558, '& $-59.0$', 'Table C.4'), (2547, 'with operation fixed at the 2\\% evaluations', 'Table C.4 caption'),
    (2542, 'Re-optimizing operation at higher discount rates could improve the saving for this unit', 'App. C prose')])
a('D93', 'CORRECT-INCOMPLETE', [(1533, '0\\%} & $273.8^{\\text{c}}$', 'Table 7'), (1544, 'The investment exceeds the available budget at this discount rate', 'Table 7 note'),
    (1562, 'a discount rate of 0\\% yields the largest net saving among the rates examined', '4.4'), (2555, '& $273.8^{\\text{a}}$', 'Table C.4')],
  missing='Table~7 (l.1533 prints 273.8) and 4.4 (l.1562 statement)', rec='4.4, Tables~7, C.4',
  notes='as D51/D52; v8 also had Table C.4 only. Class improvement is a cost comparison; the article notes the plan exceeds the budget at 0% (Table 7 note c, Table C.4 note a)')
a('D94', 'CORRECT', [(2573, 'absorbs most of the 339.8~k\\euro{} saved in operation', 'App. C prose'), (2593, '& 339.8', 'Table C.5')])
a('D95', 'CORRECT', [(2591, '& 429.7', 'Table C.5'), (2571, 'a 21\\% reduction in operating savings', 'App. C prose (depends)')])
for d, ops in (('D96', ('No aging & 429.7', 'Cycling aging only & 386.3')), ('D97', ('Cycling aging only & 386.3', 'Cycling and calendar aging & 339.8'))):
    a(d, 'CORRECT', [(2571, 'a 21\\% reduction in operating savings due to cycling and calendar aging', 'App. C prose aggregate'),
                     (2591 if d == 'D96' else 2592, ops[0], 'Table C.5 operand'), (2592 if d == 'D96' else 2593, ops[1], 'Table C.5 operand')],
      notes=('10.1%' if d == 'D96' else '10.8%') + ' no longer printed (b5e6550 l.2407 removed); App. C prints the sum (21% = D96 + D97 = D44) and Table C.5 the operands ("App.~C, Table~C.5" would make them identifiable)')
a('D98', 'CORRECT', [(2591, '& 111.8', 'Table C.5'), (2571, 'translates into an 80\\% reduction in net savings', 'App. C prose (depends)')])
a('D99', 'CORRECT', [(2592, '& 386.3', 'Table C.5')])
a('D100', 'CORRECT', [(2592, '& 68.4', 'Table C.5')])

# ---- checks
assert sorted(A, key=lambda s: int(s[1:])) == [f'D{i}' for i in range(1, 101)], 'all 100 rows judged'
bad = []
for d, r in A.items():
    for e in r['ev']:
        ln, snip = e[0], e[1]
        text = H[int(ln[1:]) - 1] if isinstance(ln, str) else L[ln - 1]
        if norm(snip) not in norm(text):
            bad.append((d, ln, snip))
if bad:
    for b in bad: print('QUOTE NOT ON CITED LINE:', b)
    sys.exit(2)
mp = {r['id']: r for r in csv.DictReader(open(MAP, encoding='utf-8'))}
v8 = {r['no']: r for r in csv.DictReader(open(V8, encoding='utf-8'))}
assert len(mp) == 100 and len(v8) == 100
for d in mp:
    assert mp[d]['v8_tex'] == v8[d]['where_in_paper'], (d, mp[d]['v8_tex'], v8[d]['where_in_paper'])
for d, r in A.items():
    if r['verdict'] == 'CORRECT': assert r['rec'] is None and not r['wrong'] and not r['missing'], d
    else: assert r['rec'], d

def fmt(ev):
    out = []
    for e in ev:
        ln = e[0]; where = e[2] if len(e) > 2 else ''
        loc = f'highlights.tex l.{ln[1:]}' if isinstance(ln, str) else f'l.{ln}'
        out.append(f'{loc} [{where}] "{e[1]}"')
    return ' | '.join(out)

assert os.path.isdir(OUT), 'OUT_DIR must be created by the caller (after its own refuse-if-exists check)'
ids = [f'D{i}' for i in range(1, 101)]
with open(os.path.join(OUT, 'location_audit.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['id', 'v8_tex', 'proposed_tex', 'verdict', 'evidence', 'missing_primary', 'wrong_tokens', 'recommended_tex',
                'summary_mentions_43f4a56', 'notes'])
    for d in ids:
        r = A[d]; rec = r['rec'] if r['rec'] is not None else mp[d]['proposed_tex']
        w.writerow([d, mp[d]['v8_tex'], mp[d]['proposed_tex'], r['verdict'], fmt(r['ev']), r['missing'], r['wrong'], rec, r['summ'], r['notes']])
with open(os.path.join(OUT, 's12_location_map_draft2_audited.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['id', 'v8_tex', 'proposed_tex', 'audited_tex'])
    for d in ids:
        r = A[d]; w.writerow([d, mp[d]['v8_tex'], mp[d]['proposed_tex'], r['rec'] if r['rec'] is not None else mp[d]['proposed_tex']])
from collections import Counter
c = Counter(A[d]['verdict'] for d in ids)
print('verdicts:', dict(c))
for d in ids:
    if A[d]['verdict'] != 'CORRECT':
        print(d, A[d]['verdict'], '| proposed:', mp[d]['proposed_tex'], '| audited:', A[d]['rec'], '| wrong:', A[d]['wrong'], '| missing:', A[d]['missing'])
print('quotes verified:', sum(len(A[d]['ev']) for d in ids))
