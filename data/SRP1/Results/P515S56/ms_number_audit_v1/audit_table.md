# Manuscript number audit (P5.15 S56) -- full table

Manuscript clone `manuscript/6a67305f25e8348fb71380c3` at `c4003d29168977cf5c0c369cb0fd9f59ceec12e2`; main.tex sha256 `8ef11e70f533f1cc30c55c3b20943138d1698cdc101c9c514abd02c50b278164`, highlights.tex sha256 `931bf2e316f75b65a2ef45777c86934c73e6eaf980049285ee5e3af50fea29ed`. Script `p515_s56_ms_number_audit.py` sha256 `d6ed5e8ab8905cdf4c14e89a22c9ffb3997b6ce9886a6d0ba4c94c94c4c6afc7`, repository HEAD `8178917ff740a31372b093d74bd8bab21d999ede`.

Objective convention: Values in EUR are of total discounted cost at 2 % over the 15-year horizon. Tables v4 convention: F = I + gross_operational_cost(K) - TV(K), K = 300, R = 10,000 EUR, reporting band 3 kEUR; Delta F relative to x0 (no storage) unless stated. Benchmark rows (main.tex 1382-1421, 1760) are Q of the SRP1 single-scenario instance at 1x (pre-S56 W101 configuration, report_v3), not comparable with F. Appendix B.2 central-check differences are e_b = Q_b - w_b C_central (EUR of discounted cost of one block) and, for the benchmark realization, EUR per day.

Verdicts: match = the record is the written value; rounding = the record rounds half-up to the written value at its written precision; mismatch = neither; not in records = no committed artefact holds the value. "Record (in written unit)" is the record value times the scale; "rounded" is that value rounded to the written precision.

| Location | Section | As written | Record (in written unit) | Rounded | Verdict | Record id | Source | Note |
|---|---|---|---|---|---|---|---|---|
| main.tex:149 | Abstract | 108 bus | 108 | 108.0 | match | ALL_BUSES | data/SRP1/case9/case9_2025.json (+3 more) len(/nodes) per case: {'case9': 9, 'case33_1': 33, 'case33_2': 33, 'case33_3': 33} |  |
| main.tex:149 | Abstract | 15 years | 15 | 15.0 | match | HORIZON | formula: w25 + w30 + w35 with w25=YEAR_W, w30=YEAR_W_2030, w35=YEAR_W_2035 |  |
| main.tex:150 | Abstract | 1.5 multiple | 1.5 | 1.50 | match | MULT_1P5X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ladder_1p5x/summary/flex_price_multiplier/0 | bracket of the entry price: T1 dF > 0 for every plan at 1.5x (smallest +36.6 kEUR), selected plan dF = -182.4 kEUR at 2x |
| main.tex:150 | Abstract | 2 multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:151 | Abstract | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:151 | Abstract | 1 MVA | 1 | 1.00 | match | SEL_P | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:151 | Abstract | 1.25 MVA | 1.25 | 1.250 | match | P125_P | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.F.n5_y2030_p1.25_e4 (plan label) [plan label n5_y2030_p1.25_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:151 | Abstract | 4 MWh | 4 | 4.00 | match | SEL_E | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> e (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:151 | Abstract | 2030 year | 2030 | 2030.0 | match | SEL_YEAR | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> year (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:152 | Abstract | 163 kEUR | 162.979624 | 163 | rounding | SP_DF_SEL | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T4.dF.SP.n5_minus_x0/value |  |
| main.tex:152 | Abstract | 11 pct | 10.64914915 | 11 | rounding | SP_LESS_PCT | formula: 100 * (ev - sp) / ev with ev=DF_SEL_2X, sp=SP_DF_SEL |  |
| main.tex:153 | Abstract | [X] pct |  |  | not in records | PLACEHOLDER | searched: the token is the literal placeholder [X]; the nearest recorded quantity is the T3 combined aging reduction of the reference unit's value, 20.93 % (PCT_BOTH), which the Conclusions quote as 21 % |  |
| main.tex:171 | Highlights (main.tex) | 1.5 multiple | 1.5 | 1.50 | match | MULT_1P5X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ladder_1p5x/summary/flex_price_multiplier/0 | bracket of the entry price: T1 dF > 0 for every plan at 1.5x (smallest +36.6 kEUR), selected plan dF = -182.4 kEUR at 2x |
| main.tex:171 | Highlights (main.tex) | 2 multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:172 | Highlights (main.tex) | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:172 | Highlights (main.tex) | 4 MWh | 4 | 4.00 | match | SEL_E | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> e (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:172 | Highlights (main.tex) | 2030 year | 2030 | 2030.0 | match | SEL_YEAR | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> year (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:173 | Highlights (main.tex) | 11 pct | 10.64914915 | 11 | rounding | SP_LESS_PCT | formula: 100 * (ev - sp) / ev with ev=DF_SEL_2X, sp=SP_DF_SEL |  |
| main.tex:174 | Highlights (main.tex) | [X] pct |  |  | not in records | PLACEHOLDER | searched: the token is the literal placeholder [X]; the nearest recorded quantity is the T3 combined aging reduction of the reference unit's value, 20.93 % (PCT_BOTH), which the Conclusions quote as 21 % |  |
| main.tex:346 | Nomenclature | ten cycles | 10 | 10.0 | match | SP_WINDOW | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /mapping/W |  |
| main.tex:412 | 1 Introduction | 108 bus | 108 | 108.0 | match | ALL_BUSES | data/SRP1/case9/case9_2025.json (+3 more) len(/nodes) per case: {'case9': 9, 'case33_1': 33, 'case33_2': 33, 'case33_3': 33} |  |
| main.tex:1054 | 2 Framework (methods) | two count | 2 | 2.0 | match | LADDER_NODEYEARS_N | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item7/2x/ladder_node_years [reduce len] |  |
| main.tex:1056 | 2 Framework (methods) | two count | 2 | 2.0 | match | N_CANDIDATES | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/report_counts/candidates [reduce len] |  |
| main.tex:1111 | 2 Framework (methods) | 18 h | 17.9898389 | 18 | rounding | SP_WALL_MIN | formula: min(a, b, c) with a=SP_WALL_A, b=SP_WALL_B, c=SP_WALL_C |  |
| main.tex:1111 | 2 Framework (methods) | 20 h | 19.72699122 | 20 | rounding | SP_WALL_MAX | formula: max(a, b, c) with a=SP_WALL_A, b=SP_WALL_B, c=SP_WALL_C |  |
| main.tex:1113 | 2 Framework (methods) | two h | 2.011858369 | 2 | rounding | EV_WALL_MIN | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item3/ev_settled_K300_all/child_wall_h/min |  |
| main.tex:1113 | 2 Framework (methods) | three h | 2.718780714 | 3 | rounding | EV_WALL_MAX | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item3/ev_settled_K300_all/child_wall_h/max |  |
| main.tex:1131 | 2 Framework (methods) | three count | 3 | 3.0 | match | N_MARKET | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /NumMarketScenarios |  |
| main.tex:1131 | 2 Framework (methods) | three count | 3 | 3.0 | match | N_OPER | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /TransmissionNetwork/num_operation_scenarios |  |
| main.tex:1156 | 2 Framework (methods) | 4 count | 4 | 4.00 | match | VPAIR_DEN | formula: 1 / f with f=VPAIR_FRAC |  |
| main.tex:1163 | 2 Framework (methods) | ten cycles | 10 | 10.0 | match | SP_WINDOW | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /mapping/W |  |
| main.tex:1188 | 3 Case Study | 9 bus | 9 | 9.0 | match | TN_BUSES | data/SRP1/case9/case9_2025.json len(/nodes) per case: {'case9': 9} |  |
| main.tex:1188 | 3 Case Study | three count | 3 | 3.0 | match | N_ADN | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /DistributionNetworks [reduce len] |  |
| main.tex:1188 | 3 Case Study | 33 bus | 33 | 33.0 | match | DN_BUSES | data/SRP1/case33_1/case33_1_2025.json (+2 more) len(/nodes) per case: {'case33_1': 33, 'case33_2': 33, 'case33_3': 33} |  |
| main.tex:1189 | 3 Case Study | three count | 3 | 3.0 | match | N_ADN | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /DistributionNetworks [reduce len] |  |
| main.tex:1195 | 3 Case Study | 9 bus | 9 | 9.0 | match | TN_BUSES | data/SRP1/case9/case9_2025.json len(/nodes) per case: {'case9': 9} |  |
| main.tex:1195 | 3 Case Study | three count | 3 | 3.0 | match | N_ADN | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /DistributionNetworks [reduce len] |  |
| main.tex:1195 | 3 Case Study | 5 node | 5, 7, 9 | 5.0 | match | CONN_NODES | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /DistributionNetworks [reduce field_list:connection_node_id] |  |
| main.tex:1195 | 3 Case Study | 7 node | 5, 7, 9 | 7.0 | match | CONN_NODES | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /DistributionNetworks [reduce field_list:connection_node_id] |  |
| main.tex:1195 | 3 Case Study | 9 node | 5, 7, 9 | 9.0 | match | CONN_NODES | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /DistributionNetworks [reduce field_list:connection_node_id] |  |
| main.tex:1195 | 3 Case Study | 33 bus | 33 | 33.0 | match | DN_BUSES | data/SRP1/case33_1/case33_1_2025.json (+2 more) len(/nodes) per case: {'case33_1': 33, 'case33_2': 33, 'case33_3': 33} |  |
| main.tex:1195 | 3 Case Study | 1 bus | 1 | 1.0 | match | ADN_REF_BUS | data/SRP1/case33_1/case33_1_2025.json (+2 more) /generators[type=REF]/bus per case: {'case33_1': [1], 'case33_2': [1], 'case33_3': [1]} |  |
| main.tex:1195 | 3 Case Study | 1 bus | 1 | 1.0 | match | ADN_REF_BUS | data/SRP1/case33_1/case33_1_2025.json (+2 more) /generators[type=REF]/bus per case: {'case33_1': [1], 'case33_2': [1], 'case33_3': [1]} | every ADN bus except bus 1 carries a flexible load (ADN_FL = 32 of 33) |
| main.tex:1203 | 3 Case Study | 15 years | 15 | 15.0 | match | HORIZON | formula: w25 + w30 + w35 with w25=YEAR_W, w30=YEAR_W_2030, w35=YEAR_W_2035 |  |
| main.tex:1203 | 3 Case Study | 2040 year | 2040 | 2040.0 | match | HORIZON_END | formula: ylast + w35 with ylast=YEAR_LAST, w35=YEAR_W_2035 |  |
| main.tex:1203 | 3 Case Study | 2025 year | 2025, 2030, 2035 | 2025.0 | match | YEARS | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Years [reduce keys] |  |
| main.tex:1203 | 3 Case Study | 2030 year | 2025, 2030, 2035 | 2030.0 | match | YEARS | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Years [reduce keys] |  |
| main.tex:1203 | 3 Case Study | 2035 year | 2025, 2030, 2035 | 2035.0 | match | YEARS | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Years [reduce keys] |  |
| main.tex:1203 | 3 Case Study | five years | 5 | 5.0 | match | YEAR_W | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Years/2025 |  |
| main.tex:1204 | 3 Case Study | four count | 4 | 4.0 | match | DAYS_N | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Days [reduce len] |  |
| main.tex:1204 | 3 Case Study | 92 days | 92 | 92.0 | match | DAYS_SPRING | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Days/Spring |  |
| main.tex:1204 | 3 Case Study | 91 days | 91 | 91.0 | match | DAYS_SUMMER | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Days/Summer |  |
| main.tex:1204 | 3 Case Study | 91 days | 91 | 91.0 | match | DAYS_AUTUMN | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Days/Autumn |  |
| main.tex:1204 | 3 Case Study | 91 days | 91 | 91.0 | match | DAYS_WINTER | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Days/Winter |  |
| main.tex:1205 | 3 Case Study | three count | 3 | 3.0 | match | N_MARKET | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /NumMarketScenarios |  |
| main.tex:1205 | 3 Case Study | three count | 3 | 3.0 | match | N_OPER | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /TransmissionNetwork/num_operation_scenarios |  |
| main.tex:1206 | 3 Case Study | nine count | 9 | 9.0 | match | N_JOINT | formula: m * o with m=N_MARKET, o=N_OPER |  |
| main.tex:1211 | 3 Case Study | three count | 3 | 3.0 | match | N_ADN | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /DistributionNetworks [reduce len] |  |
| main.tex:1222 | 3 Case Study | 2025 year | 2025, 2030, 2035 | 2025.0 | match | YEARS | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Years [reduce keys] |  |
| main.tex:1222 | 3 Case Study | 2030 year | 2025, 2030, 2035 | 2030.0 | match | YEARS | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Years [reduce keys] |  |
| main.tex:1222 | 3 Case Study | 2035 year | 2025, 2030, 2035 | 2035.0 | match | YEARS | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Years [reduce keys] |  |
| main.tex:1224 | 3 Case Study | 85 MW | 85 | 85.0 | match | RES_case9_2025_WIND | data/SRP1/case9/case9_2025.json sum of /generators[type=WIND, status=1]/Pmax (3 units, MW) |  |
| main.tex:1224 | 3 Case Study | 130 MW | 130 | 130.0 | match | RES_case9_2030_WIND | data/SRP1/case9/case9_2030.json sum of /generators[type=WIND, status=1]/Pmax (3 units, MW) |  |
| main.tex:1224 | 3 Case Study | 150 MW | 150 | 150.0 | match | RES_case9_2035_WIND | data/SRP1/case9/case9_2035.json sum of /generators[type=WIND, status=1]/Pmax (3 units, MW) |  |
| main.tex:1225 | 3 Case Study | 47 MW | 47 | 47.0 | match | RES_case9_2025_PV | data/SRP1/case9/case9_2025.json sum of /generators[type=PV, status=1]/Pmax (3 units, MW) |  |
| main.tex:1225 | 3 Case Study | 75 MW | 75 | 75.0 | match | RES_case9_2030_PV | data/SRP1/case9/case9_2030.json sum of /generators[type=PV, status=1]/Pmax (3 units, MW) |  |
| main.tex:1225 | 3 Case Study | 95 MW | 95 | 95.0 | match | RES_case9_2035_PV | data/SRP1/case9/case9_2035.json sum of /generators[type=PV, status=1]/Pmax (3 units, MW) |  |
| main.tex:1227 | 3 Case Study | 5 node | 5, 7, 9 | 5.0 | match | CONN_NODES | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /DistributionNetworks [reduce field_list:connection_node_id] | case33_1 is connected at node 5 (instance file) |
| main.tex:1227 | 3 Case Study | 40 MW | 40 | 40.00 | match | RES_case33_1_2025_WIND | data/SRP1/case33_1/case33_1_2025.json sum of /generators[type=WIND, status=1]/Pmax (1 units, MW) |  |
| main.tex:1227 | 3 Case Study | 50 MW | 50 | 50.00 | match | RES_case33_1_2030_WIND | data/SRP1/case33_1/case33_1_2030.json sum of /generators[type=WIND, status=1]/Pmax (1 units, MW) |  |
| main.tex:1227 | 3 Case Study | 50 MW | 50 | 50.00 | match | RES_case33_1_2035_WIND | data/SRP1/case33_1/case33_1_2035.json sum of /generators[type=WIND, status=1]/Pmax (1 units, MW) |  |
| main.tex:1228 | 3 Case Study | 43 MW | 43 | 43.00 | match | RES_case33_1_2025_PV | data/SRP1/case33_1/case33_1_2025.json sum of /generators[type=PV, status=1]/Pmax (3 units, MW) |  |
| main.tex:1228 | 3 Case Study | 60 MW | 60 | 60.00 | match | RES_case33_1_2030_PV | data/SRP1/case33_1/case33_1_2030.json sum of /generators[type=PV, status=1]/Pmax (3 units, MW) |  |
| main.tex:1228 | 3 Case Study | 90 MW | 90 | 90.00 | match | RES_case33_1_2035_PV | data/SRP1/case33_1/case33_1_2035.json sum of /generators[type=PV, status=1]/Pmax (3 units, MW) |  |
| main.tex:1230 | 3 Case Study | 7 node | 5, 7, 9 | 7.0 | match | CONN_NODES | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /DistributionNetworks [reduce field_list:connection_node_id] | case33_2 is connected at node 7 |
| main.tex:1230 | 3 Case Study | 80 MW | 80 | 80.00 | match | RES_case33_2_2025_WIND | data/SRP1/case33_2/case33_2_2025.json sum of /generators[type=WIND, status=1]/Pmax (2 units, MW) |  |
| main.tex:1230 | 3 Case Study | 90 MW | 90 | 90.00 | match | RES_case33_2_2030_WIND | data/SRP1/case33_2/case33_2_2030.json sum of /generators[type=WIND, status=1]/Pmax (2 units, MW) |  |
| main.tex:1230 | 3 Case Study | 90 MW | 90 | 90.00 | match | RES_case33_2_2035_WIND | data/SRP1/case33_2/case33_2_2035.json sum of /generators[type=WIND, status=1]/Pmax (2 units, MW) |  |
| main.tex:1231 | 3 Case Study | 20 MW | 20 | 20.00 | match | RES_case33_2_2025_PV | data/SRP1/case33_2/case33_2_2025.json sum of /generators[type=PV, status=1]/Pmax (2 units, MW) |  |
| main.tex:1231 | 3 Case Study | 30 MW | 30 | 30.00 | match | RES_case33_2_2030_PV | data/SRP1/case33_2/case33_2_2030.json sum of /generators[type=PV, status=1]/Pmax (2 units, MW) |  |
| main.tex:1231 | 3 Case Study | 50 MW | 50 | 50.00 | match | RES_case33_2_2035_PV | data/SRP1/case33_2/case33_2_2035.json sum of /generators[type=PV, status=1]/Pmax (2 units, MW) |  |
| main.tex:1233 | 3 Case Study | 9 node | 5, 7, 9 | 9.0 | match | CONN_NODES | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /DistributionNetworks [reduce field_list:connection_node_id] | case33_3 is connected at node 9 |
| main.tex:1233 | 3 Case Study | 20 MW | 20 | 20.00 | match | RES_case33_3_2025_WIND | data/SRP1/case33_3/case33_3_2025.json sum of /generators[type=WIND, status=1]/Pmax (1 units, MW) |  |
| main.tex:1233 | 3 Case Study | 50 MW | 50 | 50.00 | match | RES_case33_3_2030_WIND | data/SRP1/case33_3/case33_3_2030.json sum of /generators[type=WIND, status=1]/Pmax (1 units, MW) |  |
| main.tex:1233 | 3 Case Study | 50 MW | 50 | 50.00 | match | RES_case33_3_2035_WIND | data/SRP1/case33_3/case33_3_2035.json sum of /generators[type=WIND, status=1]/Pmax (1 units, MW) |  |
| main.tex:1234 | 3 Case Study | 90 MW | 90 | 90.00 | match | RES_case33_3_2025_PV | data/SRP1/case33_3/case33_3_2025.json sum of /generators[type=PV, status=1]/Pmax (3 units, MW) |  |
| main.tex:1234 | 3 Case Study | 90 MW | 90 | 90.00 | match | RES_case33_3_2030_PV | data/SRP1/case33_3/case33_3_2030.json sum of /generators[type=PV, status=1]/Pmax (3 units, MW) |  |
| main.tex:1234 | 3 Case Study | 120 MW | 120 | 120.00 | match | RES_case33_3_2035_PV | data/SRP1/case33_3/case33_3_2035.json sum of /generators[type=PV, status=1]/Pmax (3 units, MW) |  |
| main.tex:1240 | 3 Case Study | 32 count | 32 | 32.0 | match | ADN_FL | data/SRP1/case33_1/case33_1_2025.json (+8 more) count of /loads[fl_reg=1] per case-year (count, lowest bus, n_nodes): {"case33_1_2025": [32, 2, 33], "case33_1_2030": [32, 2, 33], "case33_1_2035": [32, 2, 33], "case33_2_2025": [32, 2, 33], "case33_2_2030": [32, 2, 33], "case33_2_2035": [32, 2, 33], "case33_3_2025": [32, 2, 33], "case33_3_2030": [32, 2, 33], "case33_3_2035": [32, 2, 33]} |  |
| main.tex:1241 | 3 Case Study | 1.25 pct | 1.25 | 1.25000 | match | GROWTH_LOAD_ADN | data/SRP1/case33_1/case33_1_operational_data.xlsx (+2 more) sheet 'Growth Factors' cell B2 |  |
| main.tex:1241 | 3 Case Study | 3.00 pct | 3 | 3.000 | match | GROWTH_FLEX_ADN | data/SRP1/case33_1/case33_1_operational_data.xlsx (+2 more) sheet 'Growth Factors' cell B3 |  |
| main.tex:1241 | 3 Case Study | three count | 3 | 3.0 | match | N_ADN | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /DistributionNetworks [reduce len] |  |
| main.tex:1242 | 3 Case Study | 2025 year | 2025 | 2025.0 | match | YEAR_FIRST | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Years [reduce min_key] | year of the TN profiles given in the supplementary material = first representative year |
| main.tex:1248 | 3 Case Study | 2.50 pct | 2.5 | 2.5000 | match | GROWTH_ENERGY_PRICE | data/SRP1/MarketData/SRP1_market_data.xlsx sheet 'Growth Factors' cell B2 |  |
| main.tex:1248 | 3 Case Study | 2.00 pct | 2 | 2.000 | match | GROWTH_FLEX_PRICE | data/SRP1/MarketData/SRP1_market_data.xlsx sheet 'Growth Factors' cell B3 |  |
| main.tex:1254 | 3 Case Study | 0.97 fraction | 0.97 | 0.970 | match | ETA_CH | shared_energy_storage.py line 14: self.eff_ch = 0.97                  # Charging efficiency, [0-1] |  |
| main.tex:1254 | 3 Case Study | 0.96 fraction | 0.96 | 0.960 | match | ETA_DCH | shared_energy_storage.py line 15: self.eff_dch = 0.96                 # Discharging efficiency, [0-1] |  |
| main.tex:1255 | 3 Case Study | 10 pct | 10 | 10.00 | match | SOC_MIN | definitions.py line 39: ENERGY_STORAGE_MIN_ENERGY_STORED = 0.10 |  |
| main.tex:1255 | 3 Case Study | 90 pct | 90 | 90.00 | match | SOC_MAX | definitions.py line 38: ENERGY_STORAGE_MAX_ENERGY_STORED = 0.90 |  |
| main.tex:1255 | 3 Case Study | 50 pct | 50 | 50.00 | match | SOC_INIT | definitions.py line 40: ENERGY_STORAGE_RELATIVE_INIT_SOC = 0.50 |  |
| main.tex:1255 | 3 Case Study | 50 pct | 50 | 50.00 | match | SOC_INIT | definitions.py line 40: ENERGY_STORAGE_RELATIVE_INIT_SOC = 0.50 | closing state = initial state (daily cyclic constraint) |
| main.tex:1256 | 3 Case Study | 15 years | 15 | 15.0 | match | T_CAL | data/SRP1/SharedESS/SRP1_ESS_Params.json /ageing/calendar_life_years |  |
| main.tex:1265 | 3 Case Study | 1 MEUR | 1 | 1.0000000 | match | BUDGET | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.B/value |  |
| main.tex:1265 | 3 Case Study | 5 MWh | 5 | 5.00 | match | MAXCAP | data/SRP1/SharedESS/SRP1_ESS_Params.json /max_capacity |  |
| main.tex:1265 | 3 Case Study | 2 pct | 2 | 2.000 | match | DISC | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /DiscountFactor |  |
| main.tex:1266 | 3 Case Study | 0.25 MVA | 0.25 | 0.250 | match | GRANULE_P | p516_lattice.py line 53: GRANULE_P_MVA = 0.25  # = p515_s47_phase_b_record.GRANULE_P_MVA (l.186) |  |
| main.tex:1266 | 3 Case Study | 0.5 MWh | 0.5 | 0.50 | match | GRANULE_E | p516_lattice.py line 54: GRANULE_E_MWH = 0.5   # = p515_s47_phase_b_record.GRANULE_E_MWH (l.187) |  |
| main.tex:1266 | 3 Case Study | 2 MWh/MVA | 2 | 2.00 | match | RATIO_MIN | data/SRP1/SharedESS/SRP1_ESS_Params.json /min_energy_to_power_factor |  |
| main.tex:1266 | 3 Case Study | 4 MWh/MVA | 4 | 4.00 | match | RATIO_MAX | data/SRP1/SharedESS/SRP1_ESS_Params.json /max_energy_to_power_factor |  |
| main.tex:1267 | 3 Case Study | three count | 3 | 3.0 | match | LATTICE_YEARS_N | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/years [reduce len] |  |
| main.tex:1267 | 3 Case Study | three count | 3 | 3.0 | match | LATTICE_YEARS_N | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/years [reduce len] |  |
| main.tex:1268 | 3 Case Study | 37{,}041 count | 37041 | 37041.0 | match | DOMAIN_EXCL_X0 | formula: n - 1 with n=DOMAIN_INCL_X0 |  |
| main.tex:1268 | 3 Case Study | 3 count | 3 | 3.00 | match | NB_MIN | data/SRP1/Results/P515S56/diag_neighbourhood_residual_v2/neighbourhood_sizes.json /summary/N_size/min |  |
| main.tex:1268 | 3 Case Study | 75 count | 75 | 75.00 | match | NB_MAX | data/SRP1/Results/P515S56/diag_neighbourhood_residual_v2/neighbourhood_sizes.json /summary/N_size/max |  |
| main.tex:1268 | 3 Case Study | 39 count | 39 | 39.00 | match | NB_MEDIAN | data/SRP1/Results/P515S56/diag_neighbourhood_residual_v2/neighbourhood_sizes.json /summary/N_size/median |  |
| main.tex:1272 | 3 Case Study | Three count | 3 | 3.0 | match | N_TRAJ | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/prob_market [reduce len] |  |
| main.tex:1273 | 3 Case Study | 2025 year | 2025 | 2025.0 | match | YEAR_FIRST | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Years [reduce min_key] |  |
| main.tex:1273 | 3 Case Study | 256.32 kEUR/MVA | 256.3173243 | 256.32 | rounding | CS_WEIGHTED_2025 | formula: p0 * c0 + p1 * c1 + p2 * c2 with p0=PROB_LOW, p1=PROB_MED, p2=PROB_HIGH, c0=CS_0_2025, c1=CS_1_2025, c2=CS_2_2025 |  |
| main.tex:1273 | 3 Case Study | 253.88 kEUR/MWh | 253.8776774 | 253.88 | rounding | CE_WEIGHTED_2025 | formula: p0 * c0 + p1 * c1 + p2 * c2 with p0=PROB_LOW, p1=PROB_MED, p2=PROB_HIGH, c0=CE_0_2025, c1=CE_1_2025, c2=CE_2_2025 |  |
| main.tex:1281 | 3 Case Study | 2025 year | 2025, 2030, 2035 | 2025.0 | match | YEARS | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Years [reduce keys] |  |
| main.tex:1281 | 3 Case Study | 2030 year | 2025, 2030, 2035 | 2030.0 | match | YEARS | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Years [reduce keys] |  |
| main.tex:1281 | 3 Case Study | 2035 year | 2025, 2030, 2035 | 2035.0 | match | YEARS | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Years [reduce keys] |  |
| main.tex:1283 | 3 Case Study | 35.00 pct | 35 | 35.000 | match | PROB_LOW | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/prob_market/0 |  |
| main.tex:1283 | 3 Case Study | 214.17 kEUR/MVA | 214.1713291 | 214.17 | rounding | CS_0_2025 | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/cost_power/0/2025 |  |
| main.tex:1283 | 3 Case Study | 168.72 kEUR/MVA | 168.7201501 | 168.72 | rounding | CS_0_2030 | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/cost_power/0/2030 |  |
| main.tex:1283 | 3 Case Study | 153.93 kEUR/MVA | 153.9292744 | 153.93 | rounding | CS_0_2035 | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/cost_power/0/2035 |  |
| main.tex:1284 | 3 Case Study | 55.00 pct | 55 | 55.000 | match | PROB_MED | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/prob_market/1 |  |
| main.tex:1284 | 3 Case Study | 267.53 kEUR/MVA | 267.5287213 | 267.53 | rounding | CS_1_2025 | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/cost_power/1/2025 |  |
| main.tex:1284 | 3 Case Study | 224.25 kEUR/MVA | 224.2502933 | 224.25 | rounding | CS_1_2030 | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/cost_power/1/2030 |  |
| main.tex:1284 | 3 Case Study | 206.96 kEUR/MVA | 206.9582578 | 206.96 | rounding | CS_1_2035 | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/cost_power/1/2035 |  |
| main.tex:1285 | 3 Case Study | 10.00 pct | 10 | 10.00 | match | PROB_HIGH | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/prob_market/2 |  |
| main.tex:1285 | 3 Case Study | 342.17 kEUR/MVA | 342.1656238 | 342.17 | rounding | CS_2_2025 | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/cost_power/2/2025 |  |
| main.tex:1285 | 3 Case Study | 278.10 kEUR/MVA | 278.0970387 | 278.10 | rounding | CS_2_2030 | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/cost_power/2/2030 |  |
| main.tex:1285 | 3 Case Study | 268.58 kEUR/MVA | 268.5767234 | 268.58 | rounding | CS_2_2035 | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/cost_power/2/2035 |  |
| main.tex:1287 | 3 Case Study | 35.00 pct | 35 | 35.000 | match | PROB_LOW | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/prob_market/0 |  |
| main.tex:1287 | 3 Case Study | 212.13 kEUR/MWh | 212.1328309 | 212.13 | rounding | CE_0_2025 | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/cost_energy/0/2025 |  |
| main.tex:1287 | 3 Case Study | 167.11 kEUR/MWh | 167.1142595 | 167.11 | rounding | CE_0_2030 | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/cost_energy/0/2030 |  |
| main.tex:1287 | 3 Case Study | 152.46 kEUR/MWh | 152.4641644 | 152.46 | rounding | CE_0_2035 | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/cost_energy/0/2035 |  |
| main.tex:1288 | 3 Case Study | 55.00 pct | 55 | 55.000 | match | PROB_MED | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/prob_market/1 |  |
| main.tex:1288 | 3 Case Study | 264.98 kEUR/MWh | 264.9823635 | 264.98 | rounding | CE_1_2025 | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/cost_energy/1/2025 |  |
| main.tex:1288 | 3 Case Study | 222.12 kEUR/MWh | 222.1158628 | 222.12 | rounding | CE_1_2030 | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/cost_energy/1/2030 |  |
| main.tex:1288 | 3 Case Study | 204.99 kEUR/MWh | 204.9884141 | 204.99 | rounding | CE_1_2035 | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/cost_energy/1/2035 |  |
| main.tex:1289 | 3 Case Study | 10.00 pct | 10 | 10.00 | match | PROB_HIGH | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/prob_market/2 |  |
| main.tex:1289 | 3 Case Study | 338.91 kEUR/MWh | 338.9088667 | 338.91 | rounding | CE_2_2025 | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/cost_energy/2/2025 |  |
| main.tex:1289 | 3 Case Study | 275.45 kEUR/MWh | 275.450091 | 275.45 | rounding | CE_2_2030 | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/cost_energy/2/2030 |  |
| main.tex:1289 | 3 Case Study | 266.02 kEUR/MWh | 266.0203907 | 266.02 | rounding | CE_2_2035 | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /instance/lattice/cost_energy/2/2035 |  |
| main.tex:1297 | 3 Case Study | 0.985 fraction | 0.985 | 0.9850 | match | AG_PHI | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.set.phi.baseline/value |  |
| main.tex:1297 | 3 Case Study | 0.70 fraction | 0.7 | 0.70 | match | AG_SOHMIN | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.cal.minimum_soh/value |  |
| main.tex:1298 | 3 Case Study | Two count | 2 | 2.0 | match | N_AGE_ALTS | formula: n - 1 with n=N_AGE_SETTINGS |  |
| main.tex:1298 | 3 Case Study | one fraction | 1 | 1.00 | match | AG_SOH_NONE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.minsoh.no_ageing/value |  |
| main.tex:1319 | 3 Case Study | 10\,000 cycles | 10000 | 10000.0 | match | AG_N | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.cal.cycles_n/value |  |
| main.tex:1319 | 3 Case Study | 0.80 fraction | 0.8 | 0.80 | match | AG_D | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.cal.reference_dod_d/value |  |
| main.tex:1319 | 3 Case Study | 0.80 fraction | 0.8 | 0.80 | match | AG_R | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.cal.eol_retention_r/value |  |
| main.tex:1320 | 3 Case Study | 35\,851 cycles | 35851.36094 | 35851 | rounding | AG_K | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.k/value |  |
| main.tex:1320 | 3 Case Study | 0.985 fraction | 0.985 | 0.9850 | match | AG_PHI | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.set.phi.baseline/value |  |
| main.tex:1320 | 3 Case Study | 0.70 fraction | 0.7 | 0.70 | match | AG_FLOOR_BASE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.set.floor_lower.baseline/value |  |
| main.tex:1323 | 3 Case Study | 10\,000 cycles | 10000 | 10000.0 | match | AG_N | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.cal.cycles_n/value | cycling-only arm uses the same declared calibration (T3.set.k.cycling_only = T3.k) |
| main.tex:1323 | 3 Case Study | 0.80 fraction | 0.8 | 0.80 | match | AG_D | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.cal.reference_dod_d/value |  |
| main.tex:1323 | 3 Case Study | 0.80 fraction | 0.8 | 0.80 | match | AG_R | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.cal.eol_retention_r/value |  |
| main.tex:1324 | 3 Case Study | 35\,851 cycles | 35851.36094 | 35851 | rounding | AG_K_CYC | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.set.k.cycling_only/value |  |
| main.tex:1324 | 3 Case Study | 1.000 fraction | 1 | 1.00 | match | AG_PHI_CYC | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.set.phi.cycling_only/value |  |
| main.tex:1324 | 3 Case Study | 0.70 fraction | 0.7 | 0.70 | match | AG_SOHMIN_CYC | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.set.floor_lower.cycling_only/value |  |
| main.tex:1328 | 3 Case Study | 1.000 fraction | 1 | 1.00 | match | AG_PHI_NONE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.set.phi.no_ageing/value |  |
| main.tex:1338 | 3 Case Study | two count | 2 | 2.0 | match | N_STATIC_ARR | data/SRP1/Results/P515S53/w116_benchmark_nrf/report_v3/report_v3.json /per_arm_nrf [reduce len] |  |
| main.tex:1340 | 3 Case Study | three count | 3 | 3.0 | match | N_STARTS | data/SRP1/Results/P515S53/w116_benchmark_nrf/report_v3/report_v3.json /per_arm_nrf/price_taker/n_starts |  |
| main.tex:1341 | 3 Case Study | one count | 1 | 1.0 | match | BM_N_SCEN | data/SRP1/SRP1.json /NumMarketScenarios |  |
| main.tex:1348 | 3 Case Study | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1349 | 3 Case Study | 1.5 multiple | 1.5 | 1.50 | match | MULT_1P5X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ladder_1p5x/summary/flex_price_multiplier/0 |  |
| main.tex:1349 | 3 Case Study | 3 multiple | 3 | 3.00 | match | MULT_3X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ladder_3x/summary/flex_price_multiplier/0 |  |
| main.tex:1354 | 3 Case Study | 0.25 MVA | 0.25 | 0.250 | match | REF_P | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.value.baseline (plan label) [plan label n7_y2025_p0.25_e1 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1354 | 3 Case Study | 1 MWh | 1 | 1.00 | match | REF_E | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.value.baseline (plan label) [plan label n7_y2025_p0.25_e1 -> e (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1354 | 3 Case Study | 7 node | 7 | 7.0 | match | REF_NODE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.value.baseline (plan label) [plan label n7_y2025_p0.25_e1 -> node (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1354 | 3 Case Study | 2025 year | 2025 | 2025.0 | match | REF_YEAR | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.value.baseline (plan label) [plan label n7_y2025_p0.25_e1 -> year (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1355 | 3 Case Study | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1356 | 3 Case Study | four count | 4 | 4.0 | match | N_TV_ALT | formula: n - 2 with n=N_TV_DEFS |  |
| main.tex:1357 | 3 Case Study | 2 pct | 2 | 2.000 | match | DISC | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /DiscountFactor |  |
| main.tex:1362 | 3 Case Study | 300 cycles | 300 | 300.0 | match | K | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/K/value |  |
| main.tex:1370 | 4 Results | 15 years | 15 | 15.0 | match | HORIZON | formula: w25 + w30 + w35 with w25=YEAR_W, w30=YEAR_W_2030, w35=YEAR_W_2035 |  |
| main.tex:1370 | 4 Results | 2 pct | 2 | 2.000 | match | DISC | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /DiscountFactor |  |
| main.tex:1373 | 4 Results | 10 kEUR | 10 | 10.0000 | match | R | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/R/value |  |
| main.tex:1373 | 4 Results | 3 kEUR | 3 | 3.0000 | match | BAND | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/BAND/value |  |
| main.tex:1382 | 4 Results | 90.9 MEUR | 90.8966084 | 90.9 | rounding | BM_BENEFIT | data/SRP1/Results/P515S53/w116_benchmark_nrf/report_v3/report_v3.json /claim/decomposition/price_taker_NRF_minus_coordinated_eur |  |
| main.tex:1382 | 4 Results | 12.2 pct | 12.20464982 | 12.2 | rounding | BM_PCT_OF_PT | formula: 100 * b / q with b=BM_BENEFIT, q=BM_Q_PT |  |
| main.tex:1383 | 4 Results | 77.2 pct | 77.19384617 | 77.2 | rounding | BM_SHARE_TSO | formula: 100 * t / s with t=BM_SPLIT_TSO, s=BM_SPLIT_TOTAL | split by agent (TSO / DSOs), W130; the text names it TN generation / DN flexibility |
| main.tex:1383 | 4 Results | 22.8 pct | 22.80615383 | 22.8 | rounding | BM_SHARE_DSO | formula: 100 * t / s with t=BM_SPLIT_DSO, s=BM_SPLIT_TOTAL | split by agent (DSOs), W130 |
| main.tex:1384 | 4 Results | 808.3 GWh | 808.2903001 | 808.3 | rounding | BM_CURT_PT | data/SRP1/Results/P515S53/w116_benchmark_nrf/report_v3/report_v3.json /curtailment_table/arms_and_variants_phase_A/nrf_arm_price_taker_warm_from_certified_r2/signed_parts/positive_part/mwh_day_weighted | non-negative part of curtailment (manuscript definition); net 808.2 |
| main.tex:1384 | 4 Results | 0.7 GWh | 0.72812645 | 0.7 | rounding | BM_CURT_COORD | data/SRP1/Results/P515S53/w116_benchmark_nrf/report_v3/report_v3.json /curtailment_table/coordinated/settled_cycle_181_signed_parts_from_models/positive_part/mwh_day_weighted | non-negative part; net 0.66 |
| main.tex:1385 | 4 Results | one count | 1 | 1.0 | match | BM_N_SCEN | data/SRP1/SRP1.json /NumMarketScenarios |  |
| main.tex:1393 | 4 Results | 20.5 kEUR | 20.46388114 | 20.5 | rounding | BM_NRF_COST | data/SRP1/Results/P515S55/a89_w184_w185_claims/a89_w184_w185_claims.json /part1_w184_section_4_4/differences_eur/Q_C_NRF_minus_Q_C_OPEN |  |
| main.tex:1399 | 4 Results | one count | 1 | 1.0 | match | BM_N_SCEN | data/SRP1/SRP1.json /NumMarketScenarios |  |
| main.tex:1411 | 4 Results | 653\,873.7 kEUR | 653873.7022 | 653873.7 | rounding | BM_Q_COORD | data/SRP1/Results/P515S53/w116_benchmark_nrf/report_v3/report_v3.json /coordinated/q |  |
| main.tex:1415 | 4 Results | 744\,770.3 kEUR | 744770.3106 | 744770.3 | rounding | BM_Q_PT | data/SRP1/Results/P515S53/w116_benchmark_nrf/report_v3/report_v3.json /per_arm_nrf/price_taker/q_best |  |
| main.tex:1416 | 4 Results | 0.0 kEUR | 4.241466522e-06 | 0.0 | rounding | BM_BAND_PT | data/SRP1/Results/P515S53/w116_benchmark_nrf/report_v3/report_v3.json /per_arm_nrf/price_taker/multimodality_band_eur |  |
| main.tex:1417 | 4 Results | 90\,896.6 kEUR | 90896.6084 | 90896.6 | rounding | BM_BENEFIT | data/SRP1/Results/P515S53/w116_benchmark_nrf/report_v3/report_v3.json /claim/decomposition/price_taker_NRF_minus_coordinated_eur |  |
| main.tex:1417 | 4 Results | 13.9 pct | 13.90124853 | 13.9 | rounding | BM_PCT_OF_COORD | formula: 100 * b / q with b=BM_BENEFIT, q=BM_Q_COORD |  |
| main.tex:1419 | 4 Results | 895\,049.9 kEUR | 895049.9185 | 895049.9 | rounding | BM_Q_PASSIVE | data/SRP1/Results/P515S53/w116_benchmark_nrf/report_v3/report_v3.json /per_arm_nrf/passive/q_best |  |
| main.tex:1420 | 4 Results | 25.8 kEUR | 25.80499041 | 25.8 | rounding | BM_BAND_PASSIVE | data/SRP1/Results/P515S53/w116_benchmark_nrf/report_v3/report_v3.json /per_arm_nrf/passive/multimodality_band_eur |  |
| main.tex:1421 | 4 Results | 241\,176.2 kEUR | 241176.2163 | 241176.2 | rounding | BM_PASSIVE_GAP | data/SRP1/Results/P515S53/w116_benchmark_nrf/report_v3/report_v3.json /claim/decomposition/passive_NRF_minus_coordinated_eur |  |
| main.tex:1421 | 4 Results | 36.9 pct | 36.88422022 | 36.9 | rounding | BM_PASSIVE_PCT | formula: 100 * b / q with b=BM_PASSIVE_GAP, q=BM_Q_COORD |  |
| main.tex:1430 | 4 Results | three count | 3 | 3.0 | match | N_STARTS | data/SRP1/Results/P515S53/w116_benchmark_nrf/report_v3/report_v3.json /per_arm_nrf/price_taker/n_starts |  |
| main.tex:1442 | 4 Results | five count | 5 | 5.0 | match | CONF_N | data/SRP1/Results/P515S56/phase1x_ev_confirm_v1_eval/confirm_eval.json /summary/n_plans |  |
| main.tex:1442 | 4 Results | 38.6 kEUR | 38.56708193 | 38.6 | rounding | CONF_MIN | data/SRP1/Results/P515S56/phase1x_ev_confirm_v1_eval/confirm_eval.json /summary/min_dF_set |  |
| main.tex:1442 | 4 Results | 60.8 kEUR | 60.77324379 | 60.8 | rounding | CONF_MAX | formula: max(a, b, c, d, e) with a=CONF_R0, b=CONF_R1, c=CONF_R2, d=CONF_R3, e=CONF_R4 |  |
| main.tex:1442 | 4 Results | 300 cycles | 300 | 300.0 | match | K | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/K/value |  |
| main.tex:1443 | 4 Results | 78.7 kEUR | 78.73778734 | 78.7 | rounding | DF_REF_1X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.1.0.n7_y2025_p0.25_e1/value |  |
| main.tex:1444 | 4 Results | 1.5 multiple | 1.5 | 1.50 | match | MULT_1P5X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ladder_1p5x/summary/flex_price_multiplier/0 |  |
| main.tex:1445 | 4 Results | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1445 | 4 Results | 1 MVA | 1 | 1.00 | match | SEL_P | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1445 | 4 Results | 4 MWh | 4 | 4.00 | match | SEL_E | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> e (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1445 | 4 Results | 5 node | 5 | 5.0 | match | SEL_NODE | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> node (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1445 | 4 Results | 2030 year | 2030 | 2030.0 | match | SEL_YEAR | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> year (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1445 | 4 Results | 182.4 kEUR | 182.4041097 | 182.4 | rounding | DF_SEL_2X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.2.0.n5_y2030_p1_e4/value |  |
| main.tex:1445 | 4 Results | three multiple | 3 | 3.00 | match | MULT_3X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ladder_3x/summary/flex_price_multiplier/0 |  |
| main.tex:1445 | 4 Results | 408.4 kEUR | 408.4249788 | 408.4 | rounding | DF_SEL_3X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.3.0.n5_y2030_p1_e4/value |  |
| main.tex:1446 | 4 Results | 1.5 multiple | 1.5 | 1.50 | match | MULT_1P5X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ladder_1p5x/summary/flex_price_multiplier/0 | bracket of the entry price: T1 dF > 0 for every plan at 1.5x (smallest +36.6 kEUR), selected plan dF = -182.4 kEUR at 2x |
| main.tex:1446 | 4 Results | 2 multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1447 | 4 Results | 1.5 multiple | 1.5 | 1.50 | match | MULT_1P5X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ladder_1p5x/summary/flex_price_multiplier/0 |  |
| main.tex:1447 | 4 Results | 2 multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1447 | 4 Results | three multiple | 3 | 3.00 | match | MULT_3X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ladder_3x/summary/flex_price_multiplier/0 |  |
| main.tex:1447 | 4 Results | 200 kEUR | 238.0232295 | 238 | match | LINE_MISS_SEL | formula: abs(d3 - (d2 + (d2 - d15) * (3.0 - 2.0) / (2.0 - 1.5))) with d15=DF_SEL_1P5X, d2=DF_SEL_2X, d3=DF_SEL_3X | bound "more than 200": holds for the selected plan (238.0, LINE_MISS_SEL) and the 1.25 MVA plan (255.0, LINE_MISS_P125); the reference unit, also a reduction at 3x, misses by 55.5 (LINE_MISS_REF) |
| main.tex:1452 | 4 Results | four count | 4 | 4.0 | match | N_T1_PLANS | formula: n - 1 with n=N_T1_F3 |  |
| main.tex:1452 | 4 Results | four count | 4 | 4.0 | match | N_T1_LEVELS | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json count of /cells ids with prefix 'T1.best.' |  |
| main.tex:1458 | 4 Results | 1 multiple | 1 | 1.00 | match | MULT_1X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev1x_phase/summary/flex_price_multiplier/0 |  |
| main.tex:1458 | 4 Results | 1.5 multiple | 1.5 | 1.50 | match | MULT_1P5X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ladder_1p5x/summary/flex_price_multiplier/0 |  |
| main.tex:1458 | 4 Results | 2 multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1458 | 4 Results | 3 multiple | 3 | 3.00 | match | MULT_3X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ladder_3x/summary/flex_price_multiplier/0 |  |
| main.tex:1460 | 4 Results | 665\,242.5 kEUR | 665242.4788 | 665242.5 | rounding | F0_1X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.F.1.0.x0/value |  |
| main.tex:1460 | 4 Results | 749\,409.6 kEUR | 749409.5577 | 749409.6 | rounding | F0_1P5X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.F.1.5.x0/value |  |
| main.tex:1460 | 4 Results | 812\,007.6 kEUR | 812007.6104 | 812007.6 | rounding | F0_2X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.F.2.0.x0/value |  |
| main.tex:1460 | 4 Results | 875\,787.4 kEUR | 875787.4301 | 875787.4 | rounding | F0_3X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.F.3.0.x0/value |  |
| main.tex:1463 | 4 Results | 0.25 MVA | 0.25 | 0.250 | match | REF_P | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.value.baseline (plan label) [plan label n7_y2025_p0.25_e1 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1463 | 4 Results | 1 MWh | 1 | 1.00 | match | REF_E | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.value.baseline (plan label) [plan label n7_y2025_p0.25_e1 -> e (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1463 | 4 Results | 7 node | 7 | 7.0 | match | REF_NODE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.value.baseline (plan label) [plan label n7_y2025_p0.25_e1 -> node (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1463 | 4 Results | 2025 year | 2025 | 2025.0 | match | REF_YEAR | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.value.baseline (plan label) [plan label n7_y2025_p0.25_e1 -> year (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1463 | 4 Results | +78.7 kEUR | 78.73778734 | 78.7 | rounding | DF_REF_1X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.1.0.n7_y2025_p0.25_e1/value |  |
| main.tex:1463 | 4 Results | +36.6 kEUR | 36.64229263 | 36.6 | rounding | DF_REF_1P5X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.1.5.n7_y2025_p0.25_e1/value |  |
| main.tex:1463 | 4 Results | -21.9 kEUR | -21.8516088 | -21.9 | rounding | DF_REF_2X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.2.0.n7_y2025_p0.25_e1/value |  |
| main.tex:1463 | 4 Results | -83.3 kEUR | -83.30062577 | -83.3 | rounding | DF_REF_3X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.3.0.n7_y2025_p0.25_e1/value |  |
| main.tex:1464 | 4 Results | 1 MVA | 1 | 1.00 | match | SEL_P | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1464 | 4 Results | 4 MWh | 4 | 4.00 | match | SEL_E | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> e (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1464 | 4 Results | 5 node | 5 | 5.0 | match | SEL_NODE | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> node (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1464 | 4 Results | 2030 year | 2030 | 2030.0 | match | SEL_YEAR | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> year (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1464 | 4 Results | +49.6 kEUR | 49.61793965 | 49.6 | rounding | DF_SEL_1P5X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.1.5.n5_y2030_p1_e4/value |  |
| main.tex:1464 | 4 Results | -182.4 kEUR | -182.4041097 | -182.4 | rounding | DF_SEL_2X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.2.0.n5_y2030_p1_e4/value |  |
| main.tex:1464 | 4 Results | -408.4 kEUR | -408.4249788 | -408.4 | rounding | DF_SEL_3X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.3.0.n5_y2030_p1_e4/value |  |
| main.tex:1465 | 4 Results | 1.25 MVA | 1.25 | 1.250 | match | P125_P | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.F.n5_y2030_p1.25_e4 (plan label) [plan label n5_y2030_p1.25_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1465 | 4 Results | 4 MWh | 4 | 4.00 | match | P125_E | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.F.n5_y2030_p1.25_e4 (plan label) [plan label n5_y2030_p1.25_e4 -> e (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1465 | 4 Results | 5 node | 5 | 5.0 | match | P125_NODE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.F.n5_y2030_p1.25_e4 (plan label) [plan label n5_y2030_p1.25_e4 -> node (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1465 | 4 Results | 2030 year | 2030 | 2030.0 | match | P125_YEAR | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.F.n5_y2030_p1.25_e4 (plan label) [plan label n5_y2030_p1.25_e4 -> year (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1465 | 4 Results | +61.5 kEUR | 61.49630672 | 61.5 | rounding | DF_P125_1P5X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.1.5.n5_y2030_p1.25_e4/value |  |
| main.tex:1465 | 4 Results | -179.7 kEUR | -179.7360327 | -179.7 | rounding | DF_P125_2X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.2.0.n5_y2030_p1.25_e4/value |  |
| main.tex:1465 | 4 Results | -407.2 kEUR | -407.2360808 | -407.2 | rounding | DF_P125_3X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.3.0.n5_y2030_p1.25_e4/value |  |
| main.tex:1466 | 4 Results | 1 MVA | 1 | 1.00 | match | N9_P | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.F.3.0.n9_y2030_p1_e4 (plan label) [plan label n9_y2030_p1_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1466 | 4 Results | 4 MWh | 4 | 4.00 | match | N9_E | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.F.3.0.n9_y2030_p1_e4 (plan label) [plan label n9_y2030_p1_e4 -> e (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1466 | 4 Results | 9 node | 9 | 9.0 | match | N9_NODE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.F.3.0.n9_y2030_p1_e4 (plan label) [plan label n9_y2030_p1_e4 -> node (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1466 | 4 Results | 2030 year | 2030 | 2030.0 | match | N9_YEAR | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.F.3.0.n9_y2030_p1_e4 (plan label) [plan label n9_y2030_p1_e4 -> year (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1466 | 4 Results | +60.9 kEUR | 60.90045126 | 60.9 | rounding | DF_N9_1P5X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.1.5.n9_y2030_p1_e4/value |  |
| main.tex:1466 | 4 Results | -391.1 kEUR | -391.1208988 | -391.1 | rounding | DF_N9_3X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.3.0.n9_y2030_p1_e4/value |  |
| main.tex:1468 | 4 Results | 5 node | 5 | 5.0 | match | SEL_NODE | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> node (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1468 | 4 Results | 1 MVA | 1 | 1.00 | match | SEL_P | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1468 | 4 Results | 5 node | 5 | 5.0 | match | SEL3_NODE | plan label of SEL3X_LABEL [plan label n5_y2030_p1_e4 -> node (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1468 | 4 Results | 1 MVA | 1 | 1.00 | match | SEL3_P | plan label of SEL3X_LABEL [plan label n5_y2030_p1_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1475 | 4 Results | 2 multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1477 | 4 Results | 1 multiple | 1 | 1.00 | match | MULT_1X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev1x_phase/summary/flex_price_multiplier/0 |  |
| main.tex:1477 | 4 Results | 2 multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1477 | 4 Results | 1.5 multiple | 1.5 | 1.50 | match | MULT_1P5X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ladder_1p5x/summary/flex_price_multiplier/0 |  |
| main.tex:1477 | 4 Results | 3 multiple | 3 | 3.00 | match | MULT_3X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ladder_3x/summary/flex_price_multiplier/0 |  |
| main.tex:1478 | 4 Results | 300 cycles | 300 | 300.0 | match | K | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/K/value |  |
| main.tex:1485 | 4 Results | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1485 | 4 Results | 79 pct | 78.56516384 | 79 | rounding | FLEX_SHARE_EV | formula: 100 * f / (f + g + d) with f=DFLEX_EV, g=DGEN_EV, d=DDET_EV |  |
| main.tex:1491 | 4 Results | 1.25 MVA | 1.25 | 1.250 | match | P125_P | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.F.n5_y2030_p1.25_e4 (plan label) [plan label n5_y2030_p1.25_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1491 | 4 Results | 2.7 kEUR | 2.668076981 | 2.7 | rounding | PAIR_I | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.pair.i/value |  |
| main.tex:1491 | 4 Results | 1 MVA | 1 | 1.00 | match | SEL_P | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1491 | 4 Results | 1.25 MVA | 1.25 | 1.250 | match | P125_P | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.F.n5_y2030_p1.25_e4 (plan label) [plan label n5_y2030_p1.25_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1492 | 4 Results | 131.8 kEUR | 131.8121093 | 131.8 | rounding | TV_REOPT_NONE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T5.n5x0.reopt.no_tv/value |  |
| main.tex:1497 | 4 Results | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1510 | 4 Results | 1 MVA | 1 | 1.00 | match | SEL_P | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1510 | 4 Results | 4 MWh | 4 | 4.00 | match | SEL_E | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> e (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1510 | 4 Results | 5 node | 5 | 5.0 | match | SEL_NODE | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> node (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1510 | 4 Results | 2030 year | 2030 | 2030.0 | match | SEL_YEAR | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> year (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1510 | 4 Results | 944.7 kEUR | 944.6720861 | 944.7 | rounding | T2_I_SEL | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.I.n5_y2030_p1_e4/value |  |
| main.tex:1510 | 4 Results | -1\,076.0 kEUR | -1076.004706 | -1076.0 | rounding | DQ_SEL | formula: g - g0 with g=GROSS_SEL_2X, g0=GROSS_X0_2X |  |
| main.tex:1510 | 4 Results | 51.1 kEUR | 51.07149005 | 51.1 | rounding | T2_TV_SEL | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.TV.n5_y2030_p1_e4/value |  |
| main.tex:1510 | 4 Results | -182.4 kEUR | -182.4041097 | -182.4 | rounding | DF_SEL_2X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.2.0.n5_y2030_p1_e4/value |  |
| main.tex:1510 | 4 Results | -131.8 kEUR | -131.8121093 | -131.8 | rounding | DF_SEL_NOTV | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.noTV.dF_x0.n5_y2030_p1_e4/value |  |
| main.tex:1511 | 4 Results | 1.25 MVA | 1.25 | 1.250 | match | P125_P | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.F.n5_y2030_p1.25_e4 (plan label) [plan label n5_y2030_p1.25_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1511 | 4 Results | 4 MWh | 4 | 4.00 | match | P125_E | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.F.n5_y2030_p1.25_e4 (plan label) [plan label n5_y2030_p1.25_e4 -> e (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1511 | 4 Results | 5 node | 5 | 5.0 | match | P125_NODE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.F.n5_y2030_p1.25_e4 (plan label) [plan label n5_y2030_p1.25_e4 -> node (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1511 | 4 Results | 2030 year | 2030 | 2030.0 | match | P125_YEAR | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.F.n5_y2030_p1.25_e4 (plan label) [plan label n5_y2030_p1.25_e4 -> year (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1511 | 4 Results | 992.3 kEUR | 992.2681083 | 992.3 | rounding | T2_I_P125 | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.I.n5_y2030_p1.25_e4/value |  |
| main.tex:1511 | 4 Results | -1\,122.6 kEUR | -1122.618536 | -1122.6 | rounding | DQ_P125 | formula: g - g0 with g=GROSS_P125_2X, g0=GROSS_X0_2X |  |
| main.tex:1511 | 4 Results | 49.4 kEUR | 49.38560542 | 49.4 | rounding | T2_TV_P125 | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.TV.n5_y2030_p1.25_e4/value |  |
| main.tex:1511 | 4 Results | -179.7 kEUR | -179.7360327 | -179.7 | rounding | DF_P125_2X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.2.0.n5_y2030_p1.25_e4/value |  |
| main.tex:1511 | 4 Results | -128.3 kEUR | -128.3165651 | -128.3 | rounding | DF_P125_NOTV | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.noTV.dF_x0.n5_y2030_p1.25_e4/value |  |
| main.tex:1526 | 4 Results | 1 MVA | 1 | 1.00 | match | SEL_P | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1526 | 4 Results | 4 MWh | 4 | 4.00 | match | SEL_E | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> e (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1526 | 4 Results | 2025 year | 2025 | 2025.0 | match | YEAR_FIRST | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Years [reduce min_key] | installation year of the over-budget variant n5_y2025_p1_e4 (T2.I.n5_y2025_p1_e4) |
| main.tex:1526 | 4 Results | 1.27 MEUR | 1.271828034 | 1.27 | rounding | I_2025_EQUIV | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.I.n5_y2025_p1_e4/value |  |
| main.tex:1526 | 4 Results | 1 MEUR | 1 | 1.0000000 | match | BUDGET | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.B/value |  |
| main.tex:1526 | 4 Results | 0.94 MEUR | 0.9446720861 | 0.94 | rounding | T2_I_SEL | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.I.n5_y2030_p1_e4/value |  |
| main.tex:1526 | 4 Results | 2030 year | 2030 | 2030.0 | match | SEL_YEAR | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> year (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1528 | 4 Results | 2030 year | 2030 | 2030.0 | match | SEL_YEAR | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> year (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1538 | 4 Results | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1538 | 4 Results | three count | 3 | 3.0 | match | N_AGE_SETTINGS | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json count of /cells ids with prefix 'T3.value.' |  |
| main.tex:1539 | 4 Results | 2025 year | 2025 | 2025.0 | match | REF_YEAR | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.value.baseline (plan label) [plan label n7_y2025_p0.25_e1 -> year (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1540 | 4 Results | 429.7 kEUR | 429.7421701 | 429.7 | rounding | T3_VAL_NONE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.value.no_ageing/value |  |
| main.tex:1541 | 4 Results | 10 pct | 10.10442093 | 10 | rounding | PCT_CYC | formula: 100 * (vn - vc) / vn with vn=T3_VAL_NONE, vc=T3_VAL_CYC |  |
| main.tex:1541 | 4 Results | 11 pct | 10.8229069 | 11 | rounding | PCT_CAL_FURTHER | formula: 100 * (vc - vb) / vn with vn=T3_VAL_NONE, vc=T3_VAL_CYC, vb=T3_VAL_BASE | base = no-aging value (10.82 %); relative to the cycling-only value the step is 12.0 % (PCT_CAL_FURTHER_REL_CYC) |
| main.tex:1541 | 4 Results | 21 pct | 20.92732783 | 21 | rounding | PCT_BOTH | formula: 100 * (vn - vb) / vn with vn=T3_VAL_NONE, vb=T3_VAL_BASE |  |
| main.tex:1541 | 4 Results | 339.8 kEUR | 339.8086173 | 339.8 | rounding | T3_VAL_BASE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.value.baseline/value |  |
| main.tex:1542 | 4 Results | 318.0 kEUR | 317.9570085 | 318.0 | rounding | T3_I | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.I.baseline/value |  |
| main.tex:1542 | 4 Results | three count | 3 | 3.0 | match | N_AGE_SETTINGS | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json count of /cells ids with prefix 'T3.value.' |  |
| main.tex:1542 | 4 Results | 111.8 kEUR | 111.7851615 | 111.8 | rounding | T3_VMI_NONE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.vmi.no_ageing/value |  |
| main.tex:1542 | 4 Results | 21.9 kEUR | 21.8516088 | 21.9 | rounding | T3_VMI_BASE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.vmi.baseline/value |  |
| main.tex:1548 | 4 Results | three count | 3 | 3.0 | match | N_AGE_SETTINGS | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json count of /cells ids with prefix 'T3.value.' |  |
| main.tex:1548 | 4 Results | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1562 | 4 Results | 339.8 kEUR | 339.8086173 | 339.8 | rounding | T3_VAL_BASE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.value.baseline/value |  |
| main.tex:1562 | 4 Results | 21.9 kEUR | 21.8516088 | 21.9 | rounding | T3_VMI_BASE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.vmi.baseline/value |  |
| main.tex:1562 | 4 Results | 0.85 EFC/day | 0.8527507716 | 0.85 | rounding | T3_EFC_BASE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.efc.baseline/value |  |
| main.tex:1562 | 4 Results | 0.80 fraction | 0.7974691254 | 0.80 | rounding | T3_AE_BASE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.ae.baseline/value |  |
| main.tex:1562 | 4 Results | 0.70 fraction | 0.69999999 | 0.70 | rounding | T3_MINSOH_BASE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.minsoh.baseline/value |  |
| main.tex:1562 | 4 Results | 2035 year | 2035 | 2035.0 | match | T3_FLOOR_BASE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.floor.baseline/value |  |
| main.tex:1563 | 4 Results | 386.3 kEUR | 386.3192123 | 386.3 | rounding | T3_VAL_CYC | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.value.cycling_only/value |  |
| main.tex:1563 | 4 Results | 68.4 kEUR | 68.36220377 | 68.4 | rounding | T3_VMI_CYC | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.vmi.cycling_only/value |  |
| main.tex:1563 | 4 Results | 1.23 EFC/day | 1.229707917 | 1.23 | rounding | T3_EFC_CYC | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.efc.cycling_only/value |  |
| main.tex:1563 | 4 Results | 0.89 fraction | 0.8862857599 | 0.89 | rounding | T3_AE_CYC | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.ae.cycling_only/value |  |
| main.tex:1563 | 4 Results | 0.83 fraction | 0.8290474159 | 0.83 | rounding | T3_MINSOH_CYC | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.minsoh.cycling_only/value |  |
| main.tex:1564 | 4 Results | 429.7 kEUR | 429.7421701 | 429.7 | rounding | T3_VAL_NONE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.value.no_ageing/value |  |
| main.tex:1564 | 4 Results | 111.8 kEUR | 111.7851615 | 111.8 | rounding | T3_VMI_NONE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.vmi.no_ageing/value |  |
| main.tex:1564 | 4 Results | 1.35 EFC/day | 1.349722055 | 1.35 | rounding | T3_EFC_NONE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.efc.no_ageing/value |  |
| main.tex:1564 | 4 Results | 1.00 fraction | 1 | 1.00 | match | T3_AE_NONE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.ae.no_ageing/value |  |
| main.tex:1564 | 4 Results | 1.00 fraction | 1 | 1.00 | match | T3_MINSOH_NONE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.minsoh.no_ageing/value |  |
| main.tex:1571 | 4 Results | 318.0 kEUR | 317.9570085 | 318.0 | rounding | T3_I | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.I.baseline/value |  |
| main.tex:1573 | 4 Results | 0.70 fraction | 0.7 | 0.70 | match | AG_SOHMIN | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.cal.minimum_soh/value |  |
| main.tex:1580 | 4 Results | 80 pct | 79.74691254 | 80 | rounding | T3_AE_BASE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.ae.baseline/value |  |
| main.tex:1580 | 4 Results | 0.70 fraction | 0.69999999 | 0.70 | rounding | T3_MINSOH_BASE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.minsoh.baseline/value |  |
| main.tex:1580 | 4 Results | 2035 year | 2035 | 2035.0 | match | T3_FLOOR_BASE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.floor.baseline/value |  |
| main.tex:1581 | 4 Results | 0.09 MWh | 0.0885294781 | 0.09 | rounding | SOC_LO_2025 | data/SRP1/Results/P515S56/ms_figures_v1/ms_figures_data.json /figure_a/limits/0/lower_mwh |  |
| main.tex:1581 | 4 Results | 0.80 MWh | 0.7967653029 | 0.80 | rounding | SOC_HI_2025 | data/SRP1/Results/P515S56/ms_figures_v1/ms_figures_data.json /figure_a/limits/0/upper_mwh |  |
| main.tex:1581 | 4 Results | 2025 year | 2025 | 2025.0 | match | SOC_FIG_YEAR0 | data/SRP1/Results/P515S56/ms_figures_v1/ms_figures_data.json /figure_a/limits/0/year |  |
| main.tex:1581 | 4 Results | 0.07 MWh | 0.069999999 | 0.069999999000043710 | match | SOC_LO_2035 | data/SRP1/Results/P515S56/ms_figures_v1/ms_figures_data.json /figure_a/limits/1/lower_mwh |  |
| main.tex:1581 | 4 Results | 0.63 MWh | 0.629999991 | 0.63 | rounding | SOC_HI_2035 | data/SRP1/Results/P515S56/ms_figures_v1/ms_figures_data.json /figure_a/limits/1/upper_mwh |  |
| main.tex:1581 | 4 Results | 2035 year | 2035 | 2035.0 | match | SOC_FIG_YEAR1 | data/SRP1/Results/P515S56/ms_figures_v1/ms_figures_data.json /figure_a/limits/1/year |  |
| main.tex:1582 | 4 Results | 0.85 EFC/day | 0.8527507716 | 0.85 | rounding | T3_EFC_BASE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.efc.baseline/value |  |
| main.tex:1582 | 4 Results | 1.23 EFC/day | 1.229707917 | 1.23 | rounding | T3_EFC_CYC | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.efc.cycling_only/value |  |
| main.tex:1582 | 4 Results | 1.35 EFC/day | 1.349722055 | 1.35 | rounding | T3_EFC_NONE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.efc.no_ageing/value |  |
| main.tex:1582 | 4 Results | two count | 2 | 2.0 | match | N_AGE_ALTS | formula: n - 1 with n=N_AGE_SETTINGS |  |
| main.tex:1582 | 4 Results | 44 pct | 44.20484365 | 44 | rounding | PCT_EFC_CYC_MORE | formula: 100 * (c / b - 1) with c=T3_EFC_CYC, b=T3_EFC_BASE |  |
| main.tex:1582 | 4 Results | 58 pct | 58.27860846 | 58 | rounding | PCT_EFC_NONE_MORE | formula: 100 * (c / b - 1) with c=T3_EFC_NONE, b=T3_EFC_BASE |  |
| main.tex:1595 | 4 Results | four count | 4 | 4.0 | match | FIG_SOC_DAYS | data/SRP1/Results/P515S56/ms_figures_v1/ms_figures_data.json /figure_a/series [reduce distinct_field_count:day] |  |
| main.tex:1595 | 4 Results | 2025 year | 2025 | 2025.0 | match | SOC_FIG_YEAR0 | data/SRP1/Results/P515S56/ms_figures_v1/ms_figures_data.json /figure_a/limits/0/year |  |
| main.tex:1595 | 4 Results | 2035 year | 2035 | 2035.0 | match | SOC_FIG_YEAR1 | data/SRP1/Results/P515S56/ms_figures_v1/ms_figures_data.json /figure_a/limits/1/year |  |
| main.tex:1595 | 4 Results | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1595 | 4 Results | 10 pct | 10 | 10.00 | match | FIG_SOC_LOWER_FRAC | data/SRP1/Results/P515S56/ms_figures_v1/ms_figures_data.json /figure_a/limits/0/lower_fraction |  |
| main.tex:1595 | 4 Results | 90 pct | 90 | 90.00 | match | FIG_SOC_UPPER_FRAC | data/SRP1/Results/P515S56/ms_figures_v1/ms_figures_data.json /figure_a/limits/0/upper_fraction |  |
| main.tex:1602 | 4 Results | three count | 3 | 3.0 | match | FIG_SOH_ARMS | data/SRP1/Results/P515S56/ms_figures_v1/ms_figures_data.json /figure_b/series [reduce len] |  |
| main.tex:1602 | 4 Results | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1602 | 4 Results | 2025 year | 2025 | 2025.0 | match | YEAR_FIRST | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Years [reduce min_key] |  |
| main.tex:1602 | 4 Results | 2029 year | 2029 | 2029.0 | match | BLOCK_END_2025 | formula: y + w - 1 with y=YEAR_FIRST, w=YEAR_W |  |
| main.tex:1602 | 4 Results | 2030 year | 2025, 2030, 2035 | 2030.0 | match | YEARS | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Years [reduce keys] |  |
| main.tex:1602 | 4 Results | 2034 year | 2034 | 2034.0 | match | BLOCK_END_2030 | formula: 2030 + w - 1 with w=YEAR_W_2030 |  |
| main.tex:1602 | 4 Results | 2035 year | 2035 | 2035.0 | match | YEAR_LAST | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Years [reduce max_key] |  |
| main.tex:1602 | 4 Results | 2039 year | 2039 | 2039.0 | match | BLOCK_END_2035 | formula: y + w - 1 with y=YEAR_LAST, w=YEAR_W_2035 |  |
| main.tex:1602 | 4 Results | 0.70 fraction | 0.7 | 0.70 | match | FIG_SOH_FLOOR | data/SRP1/Results/P515S56/ms_figures_v1/ms_figures_data.json /figure_b/floor/value |  |
| main.tex:1616 | 4 Results | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1617 | 4 Results | 163.0 kEUR | 162.979624 | 163.0 | rounding | SP_DF_SEL | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T4.dF.SP.n5_minus_x0/value |  |
| main.tex:1617 | 4 Results | 11 pct | 10.64914915 | 11 | rounding | SP_LESS_PCT | formula: 100 * (ev - sp) / ev with ev=DF_SEL_2X, sp=SP_DF_SEL |  |
| main.tex:1618 | 4 Results | 10.0 kEUR | 10.02743443 | 10.0 | rounding | SP_DF_REF | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T4.dF.SP.n7_minus_x0/value |  |
| main.tex:1619 | 4 Results | three count | 3 | 3.0 | match | N_SP_PLANS | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json count of /cells ids with prefix 'T4.SP.F.' |  |
| main.tex:1624 | 4 Results | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1632 | 4 Results | -163.0 kEUR | -162.979624 | -163.0 | rounding | SP_DF_SEL | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T4.dF.SP.n5_minus_x0/value |  |
| main.tex:1632 | 4 Results | -182.4 kEUR | -182.4041097 | -182.4 | rounding | DF_SEL_2X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.2.0.n5_y2030_p1_e4/value |  |
| main.tex:1633 | 4 Results | -10.0 kEUR | -10.02743443 | -10.0 | rounding | SP_DF_REF | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T4.dF.SP.n7_minus_x0/value |  |
| main.tex:1633 | 4 Results | -21.9 kEUR | -21.8516088 | -21.9 | rounding | DF_REF_2X | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T1.dF.2.0.n7_y2025_p0.25_e1/value |  |
| main.tex:1634 | 4 Results | +153.0 kEUR | 152.9521896 | 153.0 | rounding | SP_DF_REF_SEL | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T4.dF.SP.n7_minus_n5/value |  |
| main.tex:1634 | 4 Results | +160.6 kEUR | 160.5525009 | 160.6 | rounding | EV_DF_REF_SEL | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T4.dF.EV.n7_minus_n5/value |  |
| main.tex:1641 | 4 Results | 1 MVA | 1 | 1.00 | match | SEL_P | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1641 | 4 Results | 4 MWh | 4 | 4.00 | match | SEL_E | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> e (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1641 | 4 Results | 5 node | 5 | 5.0 | match | SEL_NODE | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> node (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1641 | 4 Results | 2030 year | 2030 | 2030.0 | match | SEL_YEAR | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> year (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1641 | 4 Results | 0.25 MVA | 0.25 | 0.250 | match | REF_P | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.value.baseline (plan label) [plan label n7_y2025_p0.25_e1 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1641 | 4 Results | 1 MWh | 1 | 1.00 | match | REF_E | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.value.baseline (plan label) [plan label n7_y2025_p0.25_e1 -> e (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1641 | 4 Results | 7 node | 7 | 7.0 | match | REF_NODE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.value.baseline (plan label) [plan label n7_y2025_p0.25_e1 -> node (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1641 | 4 Results | 2025 year | 2025 | 2025.0 | match | REF_YEAR | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T3.value.baseline (plan label) [plan label n7_y2025_p0.25_e1 -> year (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1645 | 4 Results | 1.9 kEUR | 1.893413985 | 1.9 | rounding | SP_S_SEL | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T4.SP.S.n5_y2030_p1_e4/value |  |
| main.tex:1645 | 4 Results | ten cycles | 10 | 10.0 | match | SP_WINDOW | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /mapping/W |  |
| main.tex:1652 | 4 Results | 845.4 kEUR | 845.3648599 | 845.4 | rounding | DFLEX_EV | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T4.dec.EV.dflex/value |  |
| main.tex:1652 | 4 Results | 782.6 kEUR | 782.567752 | 782.6 | rounding | DFLEX_SP | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T4.dec.SP.dflex/value |  |
| main.tex:1652 | 4 Results | 230.6 kEUR | 230.6272466 | 230.6 | rounding | DGEN_EV | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T4.dec.EV.dgen/value |  |
| main.tex:1652 | 4 Results | 280.6 kEUR | 280.6338729 | 280.6 | rounding | DGEN_SP | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T4.dec.SP.dgen/value |  |
| main.tex:1652 | 4 Results | 51.1 kEUR | 51.07149005 | 51.1 | rounding | DTV_EV | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T4.dec.EV.dTV/value |  |
| main.tex:1652 | 4 Results | 44.4 kEUR | 44.42871373 | 44.4 | rounding | DTV_SP | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T4.dec.SP.dTV/value |  |
| main.tex:1663 | 4 Results | 131.8 kEUR | 131.8121093 | 131.8 | rounding | TV_REOPT_NONE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T5.n5x0.reopt.no_tv/value |  |
| main.tex:1663 | 4 Results | 390.1 kEUR | 390.1321558 | 390.1 | rounding | TV_REOPT_V | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T5.n5x0.reopt.v_remaining_life_plus_converter/value |  |
| main.tex:1664 | 4 Results | 1 MVA | 1 | 1.00 | match | SEL_P | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1664 | 4 Results | 1.25 MVA | 1.25 | 1.250 | match | P125_P | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.F.n5_y2030_p1.25_e4 (plan label) [plan label n5_y2030_p1.25_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1664 | 4 Results | 9.5 kEUR | 9.51956112 | 9.5 | rounding | TV_PAIR_V | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T5.pair.reopt.v_remaining_life_plus_converter/value |  |
| main.tex:1664 | 4 Results | 10.3 kEUR | 10.34702832 | 10.3 | rounding | TV_PAIR_IV | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T5.pair.reopt.iv_product_plus_converter/value |  |
| main.tex:1670 | 4 Results | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1678 | 4 Results | 1 MVA | 1 | 1.00 | match | SEL_P | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1678 | 4 Results | -182.4 kEUR | -182.4041097 | -182.4 | rounding | TV_REOPT_I | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T5.n5x0.reopt.i_product/value |  |
| main.tex:1678 | 4 Results | -388.7 kEUR | -388.6637351 | -388.7 | rounding | TV_FIXED_II_LO | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T5.n5x0.fixed.ii_min/bounds/0 |  |
| main.tex:1678 | 4 Results | -284.5 kEUR | -284.5470898 | -284.5 | rounding | TV_FIXED_II | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T5.n5x0.fixed.ii_min/value | (ii) one-sided at fixed dispatch: bracket [lower, fixed-dispatch value] |
| main.tex:1678 | 4 Results | -338.1 kEUR | -338.0717347 | -338.1 | rounding | TV_REOPT_III | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T5.n5x0.reopt.iii_remaining_life/value |  |
| main.tex:1678 | 4 Results | -234.5 kEUR | -234.4645309 | -234.5 | rounding | TV_REOPT_IV | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T5.n5x0.reopt.iv_product_plus_converter/value |  |
| main.tex:1678 | 4 Results | -390.1 kEUR | -390.1321558 | -390.1 | rounding | TV_REOPT_V | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T5.n5x0.reopt.v_remaining_life_plus_converter/value |  |
| main.tex:1678 | 4 Results | -131.8 kEUR | -131.8121093 | -131.8 | rounding | TV_REOPT_NONE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T5.n5x0.reopt.no_tv/value |  |
| main.tex:1679 | 4 Results | 1.25 MVA | 1.25 | 1.250 | match | P125_P | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.F.n5_y2030_p1.25_e4 (plan label) [plan label n5_y2030_p1.25_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1679 | 4 Results | 1 MVA | 1 | 1.00 | match | SEL_P | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1679 | 4 Results | +2.7 kEUR | 2.668076981 | 2.7 | rounding | TV_PAIR_I | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T5.pair.reopt.i_product/value |  |
| main.tex:1679 | 4 Results | +3.5 kEUR | 3.495544179 | 3.5 | rounding | TV_PAIR_III | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T5.pair.reopt.iii_remaining_life/value |  |
| main.tex:1679 | 4 Results | -10.3 kEUR | -10.34702832 | -10.3 | rounding | TV_PAIR_IV | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T5.pair.reopt.iv_product_plus_converter/value |  |
| main.tex:1679 | 4 Results | -9.5 kEUR | -9.51956112 | -9.5 | rounding | TV_PAIR_V | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T5.pair.reopt.v_remaining_life_plus_converter/value |  |
| main.tex:1679 | 4 Results | +3.5 kEUR | 3.495544179 | 3.5 | rounding | TV_PAIR_NONE | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T5.pair.reopt.no_tv/value |  |
| main.tex:1695 | 4 Results | 2 pct | 2 | 2.000 | match | DISC | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /DiscountFactor |  |
| main.tex:1696 | 4 Results | 2 pct | 2 | 2.000 | match | DISC | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /DiscountFactor |  |
| main.tex:1697 | 4 Results | 0 pct | 0, 2, 5, 8 | 0.00 | match | RATES | data/SRP1/Results/P515S56/discount_repricing_v1/discount_repricing.json /rates [reduce values_x100] |  |
| main.tex:1698 | 4 Results | 0 pct | 0, 2, 5, 8 | 0.00 | match | RATES | data/SRP1/Results/P515S56/discount_repricing_v1/discount_repricing.json /rates [reduce values_x100] |  |
| main.tex:1698 | 4 Results | 2 pct | 0, 2, 5, 8 | 2.00 | match | RATES | data/SRP1/Results/P515S56/discount_repricing_v1/discount_repricing.json /rates [reduce values_x100] |  |
| main.tex:1698 | 4 Results | 5 pct | 0, 2, 5, 8 | 5.00 | match | RATES | data/SRP1/Results/P515S56/discount_repricing_v1/discount_repricing.json /rates [reduce values_x100] |  |
| main.tex:1698 | 4 Results | 8 pct | 0, 2, 5, 8 | 8.00 | match | RATES | data/SRP1/Results/P515S56/discount_repricing_v1/discount_repricing.json /rates [reduce values_x100] |  |
| main.tex:1698 | 4 Results | 3.3 pct | 3.335206027 | 3.3 | rounding | DR_BE_REF | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T6.be.unit_minus_x0.pct/value | "at least": the recorded value is the fixed-operation root, a lower bound on the re-optimised break-even |
| main.tex:1703 | 4 Results | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1703 | 4 Results | 2 pct | 2 | 2.000 | match | DISC | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /DiscountFactor |  |
| main.tex:1711 | 4 Results | 0 pct | 0, 2, 5, 8 | 0.00 | match | RATES | data/SRP1/Results/P515S56/discount_repricing_v1/discount_repricing.json /rates [reduce values_x100] |  |
| main.tex:1711 | 4 Results | -60.0 kEUR | -60.01966356 | -60.0 | rounding | DR_REF_0 | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T6.dF.0.n7_y2025_p0.25_e1/value |  |
| main.tex:1711 | 4 Results | -273.8 kEUR | -273.784854 | -273.8 | rounding | DR_SEL_0 | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T6.dF.0.n5_y2030_p1_e4/value |  |
| main.tex:1712 | 4 Results | 2 pct | 0, 2, 5, 8 | 2.00 | match | RATES | data/SRP1/Results/P515S56/discount_repricing_v1/discount_repricing.json /rates [reduce values_x100] |  |
| main.tex:1712 | 4 Results | -21.9 kEUR | -21.8516088 | -21.9 | rounding | DR_REF_2 | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T6.dF.2.n7_y2025_p0.25_e1/value |  |
| main.tex:1712 | 4 Results | -182.4 kEUR | -182.4041097 | -182.4 | rounding | DR_SEL_2 | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T6.dF.2.n5_y2030_p1_e4/value |  |
| main.tex:1713 | 4 Results | 5 pct | 0, 2, 5, 8 | 5.00 | match | RATES | data/SRP1/Results/P515S56/discount_repricing_v1/discount_repricing.json /rates [reduce values_x100] |  |
| main.tex:1713 | 4 Results | +23.8 kEUR | 23.83735107 | 23.8 | rounding | DR_REF_5 | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T6.dF.5.n7_y2025_p0.25_e1/value |  |
| main.tex:1713 | 4 Results | -85.7 kEUR | -85.68430339 | -85.7 | rounding | DR_SEL_5 | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T6.dF.5.n5_y2030_p1_e4/value |  |
| main.tex:1714 | 4 Results | 8 pct | 0, 2, 5, 8 | 8.00 | match | RATES | data/SRP1/Results/P515S56/discount_repricing_v1/discount_repricing.json /rates [reduce values_x100] |  |
| main.tex:1714 | 4 Results | +59.0 kEUR | 59.0046091 | 59.0 | rounding | DR_REF_8 | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T6.dF.8.n7_y2025_p0.25_e1/value |  |
| main.tex:1714 | 4 Results | -22.7 kEUR | -22.74798556 | -22.7 | rounding | DR_SEL_8 | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T6.dF.8.n5_y2030_p1_e4/value |  |
| main.tex:1721 | 4 Results | 1.04 MEUR | 1.042994316 | 1.04 | rounding | DR_I_SEL_0 | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T6.I.0.n5_y2030_p1_e4/value |  |
| main.tex:1732 | 4 Results | 108 bus | 108 | 108.0 | match | ALL_BUSES | data/SRP1/case9/case9_2025.json (+3 more) len(/nodes) per case: {'case9': 9, 'case33_1': 33, 'case33_2': 33, 'case33_3': 33} |  |
| main.tex:1733 | 4 Results | nine count | 9 | 9.0 | match | N_JOINT | formula: m * o with m=N_MARKET, o=N_OPER |  |
| main.tex:1744 | 4 Results | four count | 4 | 4.0 | match | DAYS_N | data/SRP1/Results/P515S56/instances_v1/SRP1__s56_srp1grid_3x3.json /Days [reduce len] |  |
| main.tex:1760 | 5 Conclusions | 108 bus | 108 | 108.0 | match | ALL_BUSES | data/SRP1/case9/case9_2025.json (+3 more) len(/nodes) per case: {'case9': 9, 'case33_1': 33, 'case33_2': 33, 'case33_3': 33} |  |
| main.tex:1760 | 5 Conclusions | 12.2 pct | 12.20464982 | 12.2 | rounding | BM_PCT_OF_PT | formula: 100 * b / q with b=BM_BENEFIT, q=BM_Q_PT |  |
| main.tex:1766 | 5 Conclusions | 1.5 multiple | 1.5 | 1.50 | match | MULT_1P5X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ladder_1p5x/summary/flex_price_multiplier/0 | bracket of the entry price: T1 dF > 0 for every plan at 1.5x (smallest +36.6 kEUR), selected plan dF = -182.4 kEUR at 2x |
| main.tex:1766 | 5 Conclusions | 2 multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1767 | 5 Conclusions | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:1767 | 5 Conclusions | 1 MVA | 1 | 1.00 | match | SEL_P | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1767 | 5 Conclusions | 1.25 MVA | 1.25 | 1.250 | match | P125_P | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.F.n5_y2030_p1.25_e4 (plan label) [plan label n5_y2030_p1.25_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1767 | 5 Conclusions | 4 MWh | 4 | 4.00 | match | SEL_E | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> e (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1767 | 5 Conclusions | 5 node | 5 | 5.0 | match | SEL_NODE | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> node (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1767 | 5 Conclusions | 2030 year | 2030 | 2030.0 | match | SEL_YEAR | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> year (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1768 | 5 Conclusions | 11 pct | 10.64914915 | 11 | rounding | SP_LESS_PCT | formula: 100 * (ev - sp) / ev with ev=DF_SEL_2X, sp=SP_DF_SEL |  |
| main.tex:1768 | 5 Conclusions | 1 MVA | 1 | 1.00 | match | SEL_P | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1768 | 5 Conclusions | 1.25 MVA | 1.25 | 1.250 | match | P125_P | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/T2.F.n5_y2030_p1.25_e4 (plan label) [plan label n5_y2030_p1.25_e4 -> p (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| main.tex:1772 | 5 Conclusions | 21 pct | 20.92732783 | 21 | rounding | PCT_BOTH | formula: 100 * (vn - vb) / vn with vn=T3_VAL_NONE, vb=T3_VAL_BASE |  |
| main.tex:2094 | Appendix A (coordination) | ten cycles | 10 | 10.0 | match | FREEZE_N | data/SRP1/SRP1_params.json /admm/penalty_update/freeze_after_unchanged_cycles |  |
| main.tex:2094 | Appendix A (coordination) | 200 cycles | 200 | 200.0 | match | FREEZE_BACKSTOP | data/SRP1/SRP1_params.json /admm/penalty_update/freeze_backstop_cycle |  |
| main.tex:2109 | Appendix A (coordination) | ten cycles | 10 | 10.0 | match | STREAK | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /harness/required_consecutive_cycles |  |
| main.tex:2130 | Appendix A (coordination) | ten cycles | 10 | 10.0 | match | SP_WINDOW | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /mapping/W | settled check over the last W cycles (frozen mapping W = bar_window = 10) |
| main.tex:2136 | Appendix A (coordination) | ten cycles | 10 | 10.0 | match | SP_WINDOW | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /mapping/W |  |
| main.tex:2147 | Appendix A (coordination) | 2 count | 2 | 2.00 | match | AGUARD_DEN | formula: 1 / f with f=AGUARD_FRAC |  |
| main.tex:2153 | Appendix A (coordination) | three count | 3 | 3.0 | match | N_PHYS_LIMITS | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /mapping [reduce count_keys:interface_p_ceiling_mw,esso_slack_tol,tau_cl_pu] |  |
| main.tex:2153 | Appendix A (coordination) | 12.5 kW | 12.5 | 12.50000 | match | LIM_INTERFACE | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /mapping/interface_p_ceiling_mw |  |
| main.tex:2153 | Appendix A (coordination) | 5 pct | 5 | 5.00 | match | LIM_INTERFACE_PCT | formula: 100 * c / g with c=LIM_INTERFACE, g=GRANULE_P |  |
| main.tex:2153 | Appendix A (coordination) | 10^{-5} MW | 1e-05 | 0.000010 | match | LIM_ESSO | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /mapping/esso_slack_tol |  |
| main.tex:2153 | Appendix A (coordination) | 10^{-5} pu | 1e-05 | 0.000010 | match | LIM_CLOSURE | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /mapping/tau_cl_pu |  |
| main.tex:2159 | Appendix A (coordination) | 110 kW | 110.137904 | 110 | rounding | SP_PMAX_LO | formula: min(a, b, c) with a=SP_PMAX_X0, b=SP_PMAX_SEL, c=SP_PMAX_REF |  |
| main.tex:2159 | Appendix A (coordination) | 124 kW | 124.3724693 | 124 | rounding | SP_PMAX_HI | formula: max(a, b, c) with a=SP_PMAX_X0, b=SP_PMAX_SEL, c=SP_PMAX_REF |  |
| main.tex:2159 | Appendix A (coordination) | one count |  |  | not in records | SP_MAX_POINT_COUNT | searched: sp2x_v1 per_cycle_record.jsonl of the three SP runs (only the max and the omega-RMS of the TN-DN P mismatch, overall and per DN, are recorded -- no block/scenario/hour location); git grep 'argmax\|max_location' in sp2x_v1: the only hits are argmax_rms_block of the scenario-deviation dispersion (multiscenario_terminal.json, g_s39_D.json, leak_classification_s39_D.jsonl, evaluation_record.json), which is not the TN-DN mismatch; P5_15_S56_MANUSCRIPT_PASS_ANSWERS.md Decision 1 option (b) (location of the maximum not done) |  |
| main.tex:2159 | Appendix A (coordination) | 5 node | 5 | 5.0 | match | SP_PMAX_DN_SEL | data/SRP1/Results/P515S56/sp2x_v1/campaign_s56sp2x_v2_n5_y2030_p1_e4/evals/14a5eaa4967780c4_n5_y2030_p1_e4_sp2x/per_cycle_record.jsonl row {'cycle': 300} /scenario_mismatch_by_dn [reduce argmax:p_max_mw] |  |
| main.tex:2159 | Appendix A (coordination) | 2.6 kW | 2.55791661 | 2.6 | rounding | SP_PRMS_LO | formula: min(a, b, c) with a=SP_PRMS_X0, b=SP_PRMS_SEL, c=SP_PRMS_REF |  |
| main.tex:2159 | Appendix A (coordination) | 3.9 kW | 3.847039472 | 3.8 | mismatch | SP_PRMS_HI | formula: max(a, b, c) with a=SP_PRMS_X0, b=SP_PRMS_SEL, c=SP_PRMS_REF |  |
| main.tex:2160 | Appendix A (coordination) | 2.2 kEUR | 2.172783978 | 2.2 | rounding | SP_PR_MAXDIFF | formula: max(abs(s - x), abs(r - x), abs(r - s)) with x=SP_PR_X0, s=SP_PR_SEL, r=SP_PR_REF | "at most": also holds as a bound |
| main.tex:2164 | Appendix A (coordination) | three count | 3 | 3.0 | match | PILOT_INIT_N | data/SRP1/Results/P515S56/pilot_ev_v1/pilot_spec_92547279.json /init_variants/values [reduce len] |  |
| main.tex:2164 | Appendix A (coordination) | one count | 1 | 1.0 | match | PILOT_STAGED_N | data/SRP1/Results/P515S56/pilot_ev_v1/pilot_spec_92547279.json /entries [reduce count_prefix:label:staged] |  |
| main.tex:2165 | Appendix A (coordination) | three count | 3 | 3.0 | match | EEV_TERMS_N | data/SRP1/Results/P515S56/pilot_ev_v1_result_r2/pilot_result.json /e_EV_terms [reduce len] |  |
| main.tex:2165 | Appendix A (coordination) | twice count | 2 | 2.00 | match | EEV_FACTOR | formula: t / o with t=EEV_T1, o=EEV_OFFSET |  |
| main.tex:2165 | Appendix A (coordination) | 175 cycles | 175 | 175.0 | match | K_EV | data/SRP1/Results/P515S56/pilot_ev_v1_result_r2/pilot_result.json /K_EV |  |
| main.tex:2166 | Appendix A (coordination) | 17.49 kEUR | 17.49404936 | 17.49 | rounding | E_EV | data/SRP1/Results/P515S56/pilot_ev_v1_result_r2/pilot_result.json /e_EV |  |
| main.tex:2167 | Appendix A (coordination) | 10 kEUR | 10 | 10.0000 | match | R | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/R/value |  |
| main.tex:2209 | Appendix A (coordination) | 3.14.18 | 3.14.18 |  | match | IPOPT_VERSION | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /hardware/ipopt_version_sample/line [reduce regex:version ([0-9.]+),] |  |
| main.tex:2209 | Appendix A (coordination) | 6.9.5 | 6.9.5 |  | match | PYOMO_VERSION | data/SRP1/Results/P510/provenance.json /pyomo_version |  |
| main.tex:2209 | Appendix A (coordination) | 2.2.3 |  |  | not in records | HSL_VERSION | searched: git grep (tracked files, branch feature/derivative-free-planning) for 'coinhsl' (case-insensitive) and '2.2.3': no committed artefact records an HSL version 2.2.3 -- the '2.2.3' hits in committed JSON are manuscript section numbers (w177b3r_checks, w178c_letter_checks, w182c, w189_p2_structure, w190a_structure) and pandas_version (P54R/provenance_REJECTED); 2.2.3 appears only in report prose (P5_15_S56_MS_CONFIG_FACTS_REPORT.md, P5_15_S56_MANUSCRIPT_PASS_ANSWERS.md, TASKS.md), read from /usr/local/include/coin-or/hsl/CoinHslConfig.h (outside the repository; it is the COINHSL_VERSION of the ThirdParty-HSL build wrapper). The committed record of the HSL installation is data/SRP1/Results/P515S53/w159_closing_reads/w159_closing_reads.json, which identifies the HSL source as coinhsl-2023.11.17 (CoinHSL.v2023.11.17 binary archive; /usr/local/lib/libcoinhsl.2.dylib current version 5.5.0) |  |
| main.tex:2209 | Appendix A (coordination) | MA97 | ma97 |  | match | LS_NETWORK | data/SRP1/case9/case9_params.json /solver/options/linear_solver |  |
| main.tex:2209 | Appendix A (coordination) | MA57 | ma57 |  | match | LS_ESSO | data/SRP1/SharedESS/SRP1_ESS_Params.json /solver/options/linear_solver |  |
| main.tex:2214 | Appendix A (coordination) | 300 cycles | 300 | 300.0 | match | CAP_EXIT | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /harness/by_depth/exit/cap |  |
| main.tex:2215 | Appendix A (coordination) | 300 cycles | 300 | 300.0 | match | CAP_SETTLED | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /harness/by_depth/settled/cap |  |
| main.tex:2230 | Appendix B.1 (search settings) | 0.25 MVA | 0.25 | 0.250 | match | SCREEN_P | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item7/2x/screen [reduce distinct_field:p_mva] |  |
| main.tex:2230 | Appendix B.1 (search settings) | 0.5 MWh | 0.5, 1 | 0.50 | match | SCREEN_E | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item7/2x/screen [reduce distinct_field:e_mwh] |  |
| main.tex:2230 | Appendix B.1 (search settings) | 1 MWh | 0.5, 1 | 1.00 | match | SCREEN_E | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item7/2x/screen [reduce distinct_field:e_mwh] |  |
| main.tex:2230 | Appendix B.1 (search settings) | 18 count | 18 | 18.0 | match | SCREEN_N | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item7/2x/screen [reduce len] |  |
| main.tex:2231 | Appendix B.1 (search settings) | 0.5 MVA | 0.5, 1 | 0.50 | match | LADDER2X_P | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item7/2x/ladder [reduce distinct_field:p_mva] |  |
| main.tex:2231 | Appendix B.1 (search settings) | 1.0 MVA | 0.5, 1 | 1.00 | match | LADDER2X_P | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item7/2x/ladder [reduce distinct_field:p_mva] |  |
| main.tex:2231 | Appendix B.1 (search settings) | 5 node | 5, 9 | 5.0 | match | LADDER2X_NODES | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item7/2x/ladder [reduce distinct_field:node] |  |
| main.tex:2231 | Appendix B.1 (search settings) | 9 node | 5, 9 | 9.0 | match | LADDER2X_NODES | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item7/2x/ladder [reduce distinct_field:node] |  |
| main.tex:2231 | Appendix B.1 (search settings) | 2030 year | 2030 | 2030.0 | match | LADDER2X_YEARS | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item7/2x/ladder [reduce distinct_field:year] |  |
| main.tex:2231 | Appendix B.1 (search settings) | two count | 2 | 2.0 | match | LADDER_NODEYEARS_N | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item7/2x/ladder_node_years [reduce len] |  |
| main.tex:2231 | Appendix B.1 (search settings) | 2 MWh | 2, 4 | 2.00 | match | LADDER2X_E | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item7/2x/ladder [reduce distinct_field:e_mwh] |  |
| main.tex:2231 | Appendix B.1 (search settings) | 4 MWh | 2, 4 | 4.00 | match | LADDER2X_E | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item7/2x/ladder [reduce distinct_field:e_mwh] |  |
| main.tex:2231 | Appendix B.1 (search settings) | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:2231 | Appendix B.1 (search settings) | 1 MWh | 1, 2 | 1.00 | match | LADDER1X_E | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item7/1x/ladder [reduce distinct_field:e_mwh] |  |
| main.tex:2231 | Appendix B.1 (search settings) | 2 MWh | 1, 2 | 2.00 | match | LADDER1X_E | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item7/1x/ladder [reduce distinct_field:e_mwh] |  |
| main.tex:2232 | Appendix B.1 (search settings) | two count | 2 | 2.0 | match | N_CANDIDATES | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/report_counts/candidates [reduce len] |  |
| main.tex:2232 | Appendix B.1 (search settings) | 300 cycles | 300 | 300.0 | match | CAP_SETTLED | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /harness/by_depth/settled/cap |  |
| main.tex:2238 | Appendix B.1 (search settings) | five count | 5 | 5.0 | match | BATCH | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /policy/block |  |
| main.tex:2239 | Appendix B.1 (search settings) | 120 h | 120 | 120.00 | match | CEIL_2X | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /phase/ceiling/ceiling_h |  |
| main.tex:2239 | Appendix B.1 (search settings) | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:2239 | Appendix B.1 (search settings) | 60 h | 60 | 60.00 | match | CEIL_1X | data/SRP1/Results/P515S56/phase1x_ev_v1/phase_spec_feb487b7.json /phase/ceiling/ceiling_h |  |
| main.tex:2240 | Appendix B.1 (search settings) | 80 count | 80 | 80.0 | match | POLL_CAP | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /policy/cap |  |
| main.tex:2244 | Appendix B.1 (search settings) | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| main.tex:2244 | Appendix B.1 (search settings) | 300 cycles | 300 | 300.0 | match | CAP_SETTLED | data/SRP1/Results/P515S56/phase2x_ev_v3/phase_spec_600bbceb.json /harness/by_depth/settled/cap |  |
| main.tex:2252 | Appendix B.2 (Numerical Record) | 110 count | 110 | 110.0 | match | ACC_EVALS | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item9_totals/n_evaluations_run |  |
| main.tex:2252 | Appendix B.2 (Numerical Record) | 30 count | 30 | 30.0 | match | ACC_RUNS | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item9_totals/n_launches |  |
| main.tex:2252 | Appendix B.2 (Numerical Record) | 106.6 h | 106.6454832 | 106.6 | rounding | ACC_HOURS | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item9_totals/launch_wall_h_sum |  |
| main.tex:2252 | Appendix B.2 (Numerical Record) | M2 | M2 |  | match | HW_CHIP | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /hardware/sysctl_now/machdep.cpu.brand_string [reduce regex:Apple (M2) Max] |  |
| main.tex:2252 | Appendix B.2 (Numerical Record) | 12 count | 12 | 12.0 | match | HW_CORES | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /hardware/sysctl_now/hw.ncpu |  |
| main.tex:2252 | Appendix B.2 (Numerical Record) | 32 GB | 32 | 32.00 | match | HW_MEM_GB | formula: b / 1073741824 with b=HW_MEMSIZE | GiB from hw.memsize (system_profiler: "Memory: 32 GB"); read 2026-12-03, not at run time |
| main.tex:2253 | Appendix B.2 (Numerical Record) | five count | 5 | 5.0 | match | EV_CONC_MAX | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item3/ev_settled_K300_all/concurrency_max/max |  |
| main.tex:2253 | Appendix B.2 (Numerical Record) | 2.0 h | 2.011858369 | 2.0 | rounding | EV_WALL_MIN | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item3/ev_settled_K300_all/child_wall_h/min |  |
| main.tex:2253 | Appendix B.2 (Numerical Record) | 2.7 h | 2.718780714 | 2.7 | rounding | EV_WALL_MAX | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item3/ev_settled_K300_all/child_wall_h/max |  |
| main.tex:2253 | Appendix B.2 (Numerical Record) | 300 cycles | 300 | 300.0 | match | K | data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json /cells/K/value |  |
| main.tex:2253 | Appendix B.2 (Numerical Record) | 18 h | 17.9898389 | 18 | rounding | SP_WALL_MIN | formula: min(a, b, c) with a=SP_WALL_A, b=SP_WALL_B, c=SP_WALL_C |  |
| main.tex:2253 | Appendix B.2 (Numerical Record) | 20 h | 19.72699122 | 20 | rounding | SP_WALL_MAX | formula: max(a, b, c) with a=SP_WALL_A, b=SP_WALL_B, c=SP_WALL_C |  |
| main.tex:2253 | Appendix B.2 (Numerical Record) | 16 GB | 16.45504102 | 16 | rounding | SP_RSS_MEAN_GB | formula: (a + b + c) / 3 / 1e9 with a=SP_RSS_A, b=SP_RSS_B, c=SP_RSS_C | "about": mean of the three SP peak child RSS, 16.41/16.45/16.51 GB (1e9 B) = 15.28-15.37 GiB |
| main.tex:2257 | Appendix B.2 (Numerical Record) | two count | 2 | 2.0 | match | CENTRAL_N_BLOCKS | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /item9_central/calibration_v5/blocks [reduce count_field_eq:C_central_status:calibrated] |  |
| main.tex:2257 | Appendix B.2 (Numerical Record) | 2025 year | 2025 | 2025.0 | match | CENTRAL_YEAR_A | data/SRP1/Results/P515S56/step4_calib_v2/calib_evaluation_20261130T082247.json /instances/A/blocks [reduce regex_key:^(\d{4})\\|Winter$] |  |
| main.tex:2257 | Appendix B.2 (Numerical Record) | 2035 year | 2035 | 2035.0 | match | CENTRAL_YEAR_B | data/SRP1/Results/P515S56/step4_calib_v2/calib_evaluation_20261130T082247.json /instances/B/blocks [reduce regex_key:^(2035)\\|Summer$] |  |
| main.tex:2257 | Appendix B.2 (Numerical Record) | 108 bus | 108 | 108.0 | match | ALL_BUSES | data/SRP1/case9/case9_2025.json (+3 more) len(/nodes) per case: {'case9': 9, 'case33_1': 33, 'case33_2': 33, 'case33_3': 33} |  |
| main.tex:2258 | Appendix B.2 (Numerical Record) | 16.7 EUR | 16.70924471 | 16.7 | rounding | CENTRAL_EB_A | data/SRP1/Results/P515S56/step4_calib_v2/calib_evaluation_20261130T082247.json /instances/A/blocks/2025\|Winter/decision/terminal/e_b |  |
| main.tex:2258 | Appendix B.2 (Numerical Record) | 114.7 EUR | 114.7403099 | 114.7 | rounding | CENTRAL_EB_B | data/SRP1/Results/P515S56/step4_calib_v2/calib_evaluation_20261130T082247.json /instances/B/blocks/2035\|Summer/decision/terminal/e_b |  |
| main.tex:2258 | Appendix B.2 (Numerical Record) | 2\times10^{-7} rel | 2.096232189e-07 | 2E-7 | rounding | CENTRAL_REL_A | formula: e / wc with e=CENTRAL_EB_A, wc=CENTRAL_WC_A |  |
| main.tex:2258 | Appendix B.2 (Numerical Record) | 2\times10^{-6} rel | 2.008935756e-06 | 0.000002 | rounding | CENTRAL_REL_B | formula: e / wc with e=CENTRAL_EB_B, wc=CENTRAL_WC_B |  |
| main.tex:2259 | Appendix B.2 (Numerical Record) | four count | 4 | 4.0 | match | OLD_CHECK_NDAYS | data/SRP1/Results/P515S55/central_check/run_v1/central_check_results.json /days [reduce len] |  |
| main.tex:2259 | Appendix B.2 (Numerical Record) | 2025 year | 2025 | 2025.0 | match | OLD_CHECK_YEAR | data/SRP1/Results/P515S55/central_check/run_v1/central_check_results.json /days/Spring/primary/solve/ipopt_records/0/year |  |
| main.tex:2259 | Appendix B.2 (Numerical Record) | 0.13 EUR | 0.1245406888 | 0.12 | mismatch | OLD_CHECK_MAXABS | formula: max(abs(a), abs(b), abs(c), abs(d)) with a=OLD_CHECK_D_SPRING, b=OLD_CHECK_D_SUMMER, c=OLD_CHECK_D_AUTUMN, d=OLD_CHECK_D_WINTER | "within": true as an upper bound (0.1245 <= 0.13); the record rounds to 0.12 |
| highlights.tex:11 | Highlights (highlights.tex) | 1.5 multiple | 1.5 | 1.50 | match | MULT_1P5X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ladder_1p5x/summary/flex_price_multiplier/0 | bracket of the entry price: T1 dF > 0 for every plan at 1.5x (smallest +36.6 kEUR), selected plan dF = -182.4 kEUR at 2x |
| highlights.tex:11 | Highlights (highlights.tex) | 2 multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| highlights.tex:12 | Highlights (highlights.tex) | twice multiple | 2 | 2.00 | match | MULT_2X | data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json /families/ev2x_phase_v2/summary/flex_price_multiplier/0 |  |
| highlights.tex:12 | Highlights (highlights.tex) | 4 MWh | 4 | 4.00 | match | SEL_E | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> e (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| highlights.tex:12 | Highlights (highlights.tex) | 2030 year | 2030 | 2030.0 | match | SEL_YEAR | plan label of SEL2X_LABEL [plan label n5_y2030_p1_e4 -> year (n<node>_y<year>_p<MVA>_e<MWh>)] |  |
| highlights.tex:13 | Highlights (highlights.tex) | 11 pct | 10.64914915 | 11 | rounding | SP_LESS_PCT | formula: 100 * (ev - sp) / ev with ev=DF_SEL_2X, sp=SP_DF_SEL |  |
| highlights.tex:14 | Highlights (highlights.tex) | [X] pct |  |  | not in records | PLACEHOLDER | searched: the token is the literal placeholder [X]; the nearest recorded quantity is the T3 combined aging reduction of the reference unit's value, 20.93 % (PCT_BOTH), which the Conclusions quote as 21 % |  |

## Excluded tokens

| Category | Rule | Count |
|---|---|---|
| E1_markup | LaTeX layout parameters (lengths, column counts, counters, document options); auto by extractor rule or by hand | 39 |
| E2_xref | auto (extractor rule): cross-references, citation keys/years, figure file names and widths, supplementary section labels | 49 |
| E3_math | constants and indices inside formulas and notation: (1+r), 1/e, 2S^ref, k+1, t-1, 365 in a definition, squares, x = 0 meaning the plan without storage | 44 |
| E3_math_index | auto (extractor rule): digits after ^ or inside _{ } / ^{ } (exponents, superscript and subscript indices: ^2, SoC^0, u^{0}) | 24 |
| E4_identifier_or_index | auto (extractor rule): digits glued to a letter, backslash or underscore (y_0, 0.71\textwidth) | 11 |
| E5_noquant | number words that state structure or definition, not a setting or measured value, in sections whose policy is "settings", plus the same in Results ("the two plans reported as one set", "one test system", "the two models") | 27 |

| Location | Token | Category | Note |
|---|---|---|---|
| main.tex:142:22 | 2 | E1_markup | auto (extractor rule) |
| main.tex:200:11 | 6 | E1_markup | auto (extractor rule) |
| main.tex:205:23 | 0 | E1_markup | auto (extractor rule) |
| main.tex:206:24 | 0 | E1_markup | auto (extractor rule) |
| main.tex:207:57 | 0.29 | E1_markup | auto (extractor rule) |
| main.tex:207:113 | 0.71 | E4_identifier_or_index | auto (extractor rule) |
| main.tex:207:128 | 2 | E1_markup | 2\tabcolsep in a column spec |
| main.tex:232:25 | -1 | E1_markup | \addtocounter{table}{-1} |
| main.tex:235:11 | 6 | E1_markup | auto (extractor rule) |
| main.tex:240:23 | 0 | E1_markup | auto (extractor rule) |
| main.tex:241:24 | 0 | E1_markup | auto (extractor rule) |
| main.tex:242:57 | 0.29 | E1_markup | auto (extractor rule) |
| main.tex:242:113 | 0.71 | E4_identifier_or_index | auto (extractor rule) |
| main.tex:242:128 | 2 | E1_markup | 2\tabcolsep in a column spec |
| main.tex:251:21 | 2 | E1_markup | auto (extractor rule) |
| main.tex:259:28 | 0 | E4_identifier_or_index | auto (extractor rule) |
| main.tex:268:21 | 2 | E1_markup | auto (extractor rule) |
| main.tex:271:31 | 0 | E3_math_index | auto (extractor rule) |
| main.tex:275:100 | 1 | E3_math | 1/e in a definition |
| main.tex:280:21 | 2 | E1_markup | auto (extractor rule) |
| main.tex:285:112 | 1 | E3_math | (1+r) in the block weight |
| main.tex:285:124 | 0 | E4_identifier_or_index | auto (extractor rule) |
| main.tex:291:25 | -1 | E1_markup | \addtocounter{table}{-1} |
| main.tex:294:11 | 6 | E1_markup | auto (extractor rule) |
| main.tex:299:23 | 0 | E1_markup | auto (extractor rule) |
| main.tex:300:24 | 0 | E1_markup | auto (extractor rule) |
| main.tex:301:57 | 0.29 | E1_markup | auto (extractor rule) |
| main.tex:301:113 | 0.71 | E4_identifier_or_index | auto (extractor rule) |
| main.tex:301:128 | 2 | E1_markup | 2\tabcolsep in a column spec |
| main.tex:310:21 | 2 | E1_markup | auto (extractor rule) |
| main.tex:331:42 | 0 | E3_math_index | auto (extractor rule) |
| main.tex:333:21 | 2 | E1_markup | auto (extractor rule) |
| main.tex:342:21 | 2 | E1_markup | auto (extractor rule) |
| main.tex:350:25 | -1 | E1_markup | \addtocounter{table}{-1} |
| main.tex:360:266 | 2025 | E2_xref | auto (extractor rule) |
| main.tex:363:354 | 2016 | E2_xref | auto (extractor rule) |
| main.tex:363:365 | 2023 | E2_xref | auto (extractor rule) |
| main.tex:368:36 | 2022 | E2_xref | auto (extractor rule) |
| main.tex:369:85 | 2023 | E2_xref | auto (extractor rule) |
| main.tex:369:156 | 2024 | E2_xref | auto (extractor rule) |
| main.tex:369:252 | 2025 | E2_xref | auto (extractor rule) |
| main.tex:371:36 | 2018 | E2_xref | auto (extractor rule) |
| main.tex:372:35 | 2021 | E2_xref | auto (extractor rule) |
| main.tex:373:27 | 2025 | E2_xref | auto (extractor rule) |
| main.tex:378:33 | 2015 | E2_xref | auto (extractor rule) |
| main.tex:378:49 | three | E5_noquant | cited work: three-stage procedure of pandzic_2015 |
| main.tex:379:47 | 2015 | E2_xref | auto (extractor rule) |
| main.tex:380:25 | 2017 | E2_xref | auto (extractor rule) |
| main.tex:382:70 | 2016 | E2_xref | auto (extractor rule) |
| main.tex:382:197 | 2018 | E2_xref | auto (extractor rule) |
| main.tex:387:25 | 2017 | E2_xref | auto (extractor rule) |
| main.tex:387:118 | 2017 | E2_xref | auto (extractor rule) |
| main.tex:388:41 | 2020 | E2_xref | auto (extractor rule) |
| main.tex:400:169 | 2023 | E2_xref | auto (extractor rule) |
| main.tex:432:20 | two | E2_xref | auto (extractor rule) |
| main.tex:437:27 | 1.00 | E2_xref | auto (extractor rule) |
| main.tex:437:54 | 4 | E2_xref | auto (extractor rule) |
| main.tex:440:15 | two | E2_xref | auto (extractor rule) |
| main.tex:485:25 | 1 | E3_math | (1+r) |
| main.tex:485:48 | 0 | E4_identifier_or_index | auto (extractor rule) |
| main.tex:500:53 | 0 | E4_identifier_or_index | auto (extractor rule) |
| main.tex:513:30 | 0 | E3_math_index | auto (extractor rule) |
| main.tex:517:49 | 0 | E3_math_index | auto (extractor rule) |
| main.tex:519:67 | 0 | E3_math_index | auto (extractor rule) |
| main.tex:524:28 | 0 | E3_math_index | auto (extractor rule) |
| main.tex:535:35 | 0 | E3_math_index | auto (extractor rule) |
| main.tex:538:142 | 0 | E3_math_index | auto (extractor rule) |
| main.tex:547:56 | 0 | E3_math_index | auto (extractor rule) |
| main.tex:549:88 | 1 | E3_math | (1+r) |
| main.tex:549:111 | 0 | E4_identifier_or_index | auto (extractor rule) |
| main.tex:551:72 | 1 | E3_math | 1 - SoH^Min |
| main.tex:558:51 | 0 | E3_math | max{0, ...} |
| main.tex:579:35 | 1 | E3_math | (1+r) |
| main.tex:579:45 | 0 | E4_identifier_or_index | auto (extractor rule) |
| main.tex:705:74 | 0 | E4_identifier_or_index | auto (extractor rule) |
| main.tex:722:31 | one | E5_noquant | structural: one network model per representative year and day |
| main.tex:850:34 | 1 | E3_math | t-1 |
| main.tex:878:74 | 0 | E3_math_index | auto (extractor rule) |
| main.tex:883:32 | 0 | E3_math | t = 0 |
| main.tex:887:12 | 0 | E3_math_index | auto (extractor rule) |
| main.tex:907:74 | 2 | E3_math_index | auto (extractor rule) |
| main.tex:908:48 | 2 | E3_math_index | auto (extractor rule) |
| main.tex:909:52 | 2 | E3_math_index | auto (extractor rule) |
| main.tex:925:48 | 2 | E3_math_index | auto (extractor rule) |
| main.tex:939:8 | two | E5_noquant | structural: the two storage representations |
| main.tex:956:32 | 365 | E3_math | 365 days in the EFC definition |
| main.tex:977:14 | 365 | E3_math | 365 days in the throughput formula |
| main.tex:978:14 | 2 | E3_math | 2 k_e E in the throughput formula |
| main.tex:986:56 | twice | E3_math | twice the rated energy: EFC definition |
| main.tex:1012:24 | 1 | E3_math | initial SoH = 1 |
| main.tex:1041:195 | 2006 | E2_xref | auto (extractor rule) |
| main.tex:1041:215 | 2019 | E2_xref | auto (extractor rule) |
| main.tex:1042:103 | 2023 | E2_xref | auto (extractor rule) |
| main.tex:1048:102 | one | E5_noquant | definition: one of the moves |
| main.tex:1048:274 | one | E5_noquant | definition: by one increment |
| main.tex:1048:397 | one | E5_noquant | definition: one cohort |
| main.tex:1053:27 | three | E5_noquant | structural: three stages of Algorithm 1 |
| main.tex:1124:8 | two | E5_noquant | structural: the two evaluations (EV, SP) |
| main.tex:1127:16 | two | E5_noquant | structural: the two models |
| main.tex:1142:8 | two | E5_noquant | definition: two plans x, x' |
| main.tex:1188:206 | 2011 | E2_xref | auto (extractor rule) |
| main.tex:1188:220 | 33 | E2_xref | auto (extractor rule) |
| main.tex:1189:117 | 1 | E2_xref | auto (extractor rule) |
| main.tex:1194:27 | 1.00 | E2_xref | auto (extractor rule) |
| main.tex:1194:56 | 2 | E2_xref | auto (extractor rule) |
| main.tex:1196:38 | 1 | E2_xref | auto (extractor rule) |
| main.tex:1220:44 | 3 | E1_markup | auto (extractor rule) |
| main.tex:1221:22 | 3 | E1_markup | auto (extractor rule) |
| main.tex:1221:24 | 5 | E1_markup | auto (extractor rule) |
| main.tex:1242:118 | 2 | E2_xref | auto (extractor rule) |
| main.tex:1243:137 | 3 | E2_xref | auto (extractor rule) |
| main.tex:1250:53 | 1 | E2_xref | auto (extractor rule) |
| main.tex:1272:143 | 2024 | E2_xref | auto (extractor rule) |
| main.tex:1297:131 | 2018 | E2_xref | auto (extractor rule) |
| main.tex:1309:27 | 4 | E1_markup | auto (extractor rule) |
| main.tex:1340:156 | 5 | E2_xref | auto (extractor rule) |
| main.tex:1346:121 | 0 | E3_math | x = 0 (the plan without storage) |
| main.tex:1371:87 | 0 | E3_math | F(0): plan without storage |
| main.tex:1372:99 | 0 | E3_math | Q(0): plan without storage |
| main.tex:1402:27 | 6 | E1_markup | auto (extractor rule) |
| main.tex:1455:27 | 5 | E1_markup | auto (extractor rule) |
| main.tex:1460:23 | 0 | E3_math | F(0) |
| main.tex:1462:21 | 5 | E1_markup | auto (extractor rule) |
| main.tex:1491:130 | two | E5_noquant | structural: the two plans reported as one set |
| main.tex:1491:156 | one | E5_noquant | structural: one set |
| main.tex:1500:27 | 5 | E1_markup | auto (extractor rule) |
| main.tex:1518:58 | 0 | E3_math | Q(0) |
| main.tex:1552:27 | 4 | E1_markup | auto (extractor rule) |
| main.tex:1588:46 | 0.48 | E2_xref | auto (extractor rule) |
| main.tex:1590:46 | 0.48 | E2_xref | auto (extractor rule) |
| main.tex:1592:46 | 0.48 | E2_xref | auto (extractor rule) |
| main.tex:1594:46 | 0.48 | E2_xref | auto (extractor rule) |
| main.tex:1601:27 | 1.00 | E2_xref | auto (extractor rule) |
| main.tex:1601:67 | 3 | E2_xref | auto (extractor rule) |
| main.tex:1627:27 | 5 | E1_markup | auto (extractor rule) |
| main.tex:1642:75 | two | E5_noquant | structural: the two models |
| main.tex:1664:204 | two | E5_noquant | structural: the two plans |
| main.tex:1664:230 | one | E5_noquant | structural: one set |
| main.tex:1673:27 | 4 | E1_markup | auto (extractor rule) |
| main.tex:1686:132 | two | E5_noquant | definition: the smaller of the two factors |
| main.tex:1706:27 | 5 | E1_markup | auto (extractor rule) |
| main.tex:1732:27 | one | E5_noquant | limitation: one test system |
| main.tex:1794:50 | 2023 | E2_xref | auto (extractor rule) |
| main.tex:1794:61 | one | E5_noquant | structural: one shared ESS agent per interface node |
| main.tex:1801:42 | one | E5_noquant | structural: one network model per year and day |
| main.tex:1802:32 | one | E5_noquant | structural: one model per interface node |
| main.tex:1803:61 | 1 | E3_math | (1+r) |
| main.tex:1803:73 | 0 | E4_identifier_or_index | auto (extractor rule) |
| main.tex:1807:4 | Two | E5_noquant | structural: two sets of consensus variables |
| main.tex:1808:181 | two | E5_noquant | structural: two channels |
| main.tex:1815:119 | 2 | E3_math | 2 S^ref |
| main.tex:1818:99 | 2023 | E2_xref | auto (extractor rule) |
| main.tex:1836:34 | 2 | E3_math | rho/2 |
| main.tex:1836:95 | 2 | E3_math_index | auto (extractor rule) |
| main.tex:1840:42 | 2 | E3_math | rho/2 |
| main.tex:1840:132 | 2 | E3_math_index | auto (extractor rule) |
| main.tex:1843:84 | 2 | E3_math | 2 S^ref |
| main.tex:1844:41 | 2 | E3_math | rho/2 |
| main.tex:1844:96 | 2 | E3_math | 2 S^ref |
| main.tex:1844:120 | 2 | E3_math_index | auto (extractor rule) |
| main.tex:1864:103 | 2 | E3_math | 2 S^ref |
| main.tex:1866:41 | 2 | E3_math | rho/2 |
| main.tex:1866:104 | 2 | E3_math | 2 S^ref |
| main.tex:1866:128 | 2 | E3_math_index | auto (extractor rule) |
| main.tex:1897:133 | one | E5_noquant | scaling statement: one euro |
| main.tex:1897:175 | one | E5_noquant | scaling statement: one euro |
| main.tex:2048:106 | three | E5_noquant | structural: three local copies (TSO, DSO, ESS agent) |
| main.tex:2048:200 | 1 | E3_math | beta = 1/(2 S^ref) |
| main.tex:2048:203 | 2 | E3_math | beta = 1/(2 S^ref) |
| main.tex:2053:17 | 1 | E3_math | k+1 |
| main.tex:2054:51 | 2 | E3_math_index | auto (extractor rule) |
| main.tex:2054:62 | 1 | E3_math | k+1 |
| main.tex:2055:45 | 2 | E3_math_index | auto (extractor rule) |
| main.tex:2062:23 | 1 | E3_math | k+1 |
| main.tex:2063:21 | 1 | E3_math | k+1 |
| main.tex:2063:47 | 1 | E3_math | k+1 |
| main.tex:2073:21 | 1 | E3_math | k+1 |
| main.tex:2073:87 | 1 | E3_math | k+1 |
| main.tex:2073:114 | 1 | E3_math | k+1 |
| main.tex:2080:23 | 1 | E3_math | k+1 |
| main.tex:2081:30 | 1 | E3_math | k+1 |
| main.tex:2081:59 | 1 | E3_math | k+1 |
| main.tex:2093:69 | 2011 | E2_xref | auto (extractor rule) |
| main.tex:2102:192 | three | E5_noquant | structural: three agents |
| main.tex:2103:134 | 2 | E3_math_index | auto (extractor rule) |
| main.tex:2103:146 | 2 | E3_math_index | auto (extractor rule) |
| main.tex:2103:181 | 2 | E3_math_index | auto (extractor rule) |
| main.tex:2104:48 | 2011 | E2_xref | auto (extractor rule) |
| main.tex:2114:86 | 2011 | E2_xref | auto (extractor rule) |
| main.tex:2135:59 | three | E5_noquant | definition: the three terms of the pair variation |
| main.tex:2188:124 | 1 | E3_math | k <- 1 |
| main.tex:2200:21 | 1 | E3_math | k <- k + 1 |
| highlights.tex:1:15 | 12 | E1_markup | auto (extractor rule) |
| highlights.tex:3:19 | 1 | E1_markup | auto (extractor rule) |
