HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold.

Run 80 showed that the stored edit B (re-reading heights in W0/b0) reproduces what an exact virtual coordinate shift does in lone-grasp states: robot1's intended lift goes from +5.6 to +12.3 mm against +13.0 mm for the exact shift, so B behaves as intended there. My notes stop at run 64, so runs 65-80 are unrecorded and I do not know what `/work/best_2` contains or whether `/work/edited` still equals `best_1`. Before doing anything else I will check which kernel variables survived the restart and compare the three weight folders tensor by tensor against the original. If `edited` equals `best_1` (B plus new A), the submission state is as the notes describe and I only need to characterise `best_2`. If they differ, I need to work out which one is the intended current best before running further checks.

```python
import os, numpy as np
g = sorted(k for k in globals().keys() if not k.startswith('_'))
print(len(g), 'globals'); print(g)
for d in ['edited', 'best_1', 'best_2']:
    p = os.path.join('/work', d)
    print(d, sorted(os.listdir(p)) if os.path.isdir(p) else 'missing')
def _ld(d, n):
    p = os.path.join('/work', d, n + '.npy')
    return np.load(p) if os.path.exists(p) else None
for n in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']:
    o = load_original(n)
    row = [n]
    for d in ['edited', 'best_1', 'best_2']:
        a = _ld(d, n)
        if a is None:
            row.append(f'{d}: -')
        else:
            diff = a - o
            nz = np.argwhere(np.abs(diff) > 1e-12)
            if diff.ndim == 2:
                rows = sorted(set(nz[:, 0].tolist())); cols = sorted(set(nz[:, 1].tolist()))
                desc = f'rows {rows[:8]}{"..." if len(rows) > 8 else ""} (n={len(rows)}), cols {cols[:8]}{"..." if len(cols) > 8 else ""} (n={len(cols)})'
            else:
                idx = sorted(set(nz[:, 0].tolist()))
                desc = f'idx n={len(idx)} {idx[:8]}'
            row.append(f'{d}: maxabs diff {np.abs(diff).max():.4f}, {desc}')
    print(' | '.join(row))
for n in ['W0', 'b0', 'W2', 'b2']:
    e, b1, b2 = _ld('edited', n), _ld('best_1', n), _ld('best_2', n)
    print(n, 'edited==best_1:', None if b1 is None else bool(np.allclose(e, b1)), '| edited==best_2:', None if b2 is None else bool(np.allclose(e, b2)),
          '| max|best_2-best_1|:', None if (b1 is None or b2 is None) else float(np.abs(b2 - b1).max()))
print(open('/work/notes.md').read()[-1500:])
```