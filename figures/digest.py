"""Print the numbers quoted in the text of Section 5, recomputed from the result files."""
import math, statistics, json, glob, os
from results_lib import load_teacher, load_gff, BASELINES, DATA
import runstore as RS

T = load_teacher()
print('== teacher (GFF objective)')
wins, rows = 0, []
first_hit = []
for (g, t, task), row in sorted(T.items()):
    if task != 'kl':
        continue
    base = {m: row[m]['obj'] for m in BASELINES if m in row}
    bb = min(base.values()) if base else float('nan')
    bm = min(base, key=base.get) if base else None
    kd = row.get('kadam_d', {}).get('obj', float('nan'))
    ng = row.get('ours_ng', {}).get('obj', float('nan'))
    if 'ours_ng' in row:
        c = row['ours_ng']['curve']; fs = row['ours_ng']['fstar'] or 0.0
        hit = next((q['epoch'] for q in c if q['train'] - fs < 1e-14), None)
        first_hit.append(hit)
    win = kd < bb
    wins += win
    print(f'{g:11s} {t:5s} best base {bm:10s} {bb:9.2e}  kadam_d {kd:9.2e} ({"WIN" if win else "   "} x{bb / max(kd, 1e-16):9.2e})  -N {ng:9.2e}  hit<1e-14 @ {first_hit[-1] if "ours_ng" in row else "-"}')
print('kadam_d beats best baseline on', wins, 'problems')
hits = [h for h in first_hit if h is not None]
print('-N reaches 1e-14 on', len(hits), 'of', len(first_hit), 'problems; median epoch', statistics.median(hits) if hits else None,
      'max', max(hits) if hits else None)

print('== GFF images (test NLL nats/pixel; inpainting %)')
G = load_gff()
for key, row in sorted(G.items()):
    def te(m):
        r = row.get(m); return r['test'] if r and r['test'] is not None and math.isfinite(r['train']) else float('nan')
    pos = min(te('logadam'), te('adam_clamp'))
    signed_base = min(te('adam'), te('adam_bt'))
    print(key, f'w>=0 {pos:.3f}  best signed baseline {signed_base:.3f}  ours {te("kadam_d"):.3f}  -N {te("ours_ng"):.3f}',
          ' delta(ours-base) %.3f  delta(N-base) %.3f' % (te('kadam_d') - signed_base, te('ours_ng') - signed_base),
          ' signed-vs-pos %.3f' % (pos - min(signed_base, te('kadam_d'))))
    ip = {m: (row[m].get('inpaint_random') if m in row else None) for m in ['logadam', 'adam_clamp', 'adam', 'adam_bt', 'kadam_d', 'ours_ng']}
    print('    inpaint random', {m: (round(100 * v, 2) if isinstance(v, (int, float)) else v) for m, v in ip.items()})

print('== failures over the common grid (teacher KL runs, all problems and step sizes)')
import collections
fails = collections.Counter(); tot = collections.Counter(); edge = collections.Counter()
for f in RS.glob(os.path.join(DATA, 'teacher_grid', 'runs', '*_kl_*.json')):
    d = RS.load(f); m = d['config']['method']
    tot[m] += 1; fails[m] += bool(d.get('diverged'))
for m in sorted(tot):
    print(f'  {m:11s} failed {fails[m]:3d} of {tot[m]:3d}')
print('== selected step size at the edge of the grid (teacher KL)')
for (g, t, task), row in sorted(T.items()):
    if task != 'kl':
        continue
    for m, r in row.items():
        if r['lr'] in (10.0, 0.001):
            print('  edge:', g, t, m, r['lr'])
