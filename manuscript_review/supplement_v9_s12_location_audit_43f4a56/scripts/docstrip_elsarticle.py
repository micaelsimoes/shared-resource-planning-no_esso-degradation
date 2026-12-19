"""Minimal docstrip: extract the <class> block of elsarticle.dtx into elsarticle.cls (scratch build only)."""
import sys
src, dst = sys.argv[1], sys.argv[2]
out = []; on = False
for line in open(src, encoding='latin-1'):
    l = line.rstrip('\n')
    if l.startswith('%<*class>'): on = True; continue
    if l.startswith('%</class>'): on = False; continue
    if not on: continue
    if l.startswith('%<'):
        g, rest = l[2:].split('>', 1)
        if g in ('class',): out.append(rest)
        continue
    if l.startswith('%'): continue
    out.append(l)
open(dst, 'w', encoding='latin-1').write('\n'.join(out) + '\n')
print(len(out), 'lines')
