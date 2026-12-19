import sys, zipfile, io
zp, out = sys.argv[1], sys.argv[2]
import os
os.makedirs(out, exist_ok=True)
z = zipfile.ZipFile(zp)
t = {n.split('/')[-1]: z.read(n).decode('utf-8') for n in z.namelist() if n.startswith('proposal/') and n.endswith('.tex')}
def rep(name, a, b):
    assert t[name].count(a) == 1, (name, a)
    t[name] = t[name].replace(a, b)
rep('s1.tex', 'Prices for downward demand flexibility were derived from the ATTEST project profiles. ',
    'Prices for downward demand flexibility were derived from the ATTEST project profiles, scaled to the base level of the case study (1$\\times$). ')
rep('s4.tex', '\\caption{Numerical settings for storage planning with expected profiles and with nine joint scenarios.}',
    '\\caption{Numerical settings of the evaluations with expected profiles and with nine joint scenarios.}')
rep('s4.tex', 'described in Appendix~A of the main article. The two rightmost',
    'described in Appendix~A of the main article. Symbols follow the nomenclature of the main article. The two rightmost')
for n, s in t.items():
    open(os.path.join(out, n), 'w', encoding='utf-8').write(s)
print(sorted(t))
