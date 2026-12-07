HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower); the policy closes its fingers on a timed, velocity-driven schedule with almost no dependence on hand height relative to the carton, so on the short carton it clamps the gable; the repair must make the close decision respect the carton top.

Reachability is not a concern: states displaced to the gate height stay within the remembered joint limits except joint 5, which already sits at its limit in recorded data, and in the far-corner episodes the hand reached z 0.83-0.84 at some point, well below the 0.90 m needed. Training success shows no clear dependence on contact height (0.75-0.95 across bins, small samples), so slightly lower grasps on the tall carton should not hurt; the far edge of the bin (y < -0.33) is hard even in training (61% versus 94%). I will now build the final gate (closing allowed from about 1.5 cm below the estimated carton top, suppression strength 6), verify that reusing the two units alone (gate strength zero) changes nothing material, re-run the per-phase side-effect check and the gate curves, write the notes, and save the edit.

```python
import os, shutil
U0, U1 = 229, 190
C0 = cand_C(d0=0.0114, kappa=250.0, a=1.5, c=0.0, u0=U0, u1=U1)   # units reused, gate strength zero (pure ablation check)
CF = cand_C(d0=0.0114, kappa=250.0, a=1.5, c=6.0, u0=U0, u1=U1)   # final candidate
def compare(Wa, Wb, X):
    oa = raw_out(f32(Wa), X); ob = raw_out(f32(Wb), X)
    return np.abs(clipa(oa[:, :7]) - clipa(ob[:, :7])).mean(), np.abs(clipa(oa[:, :7]) - clipa(ob[:, :7])).max(), ((oa[:, 7] > 0) != (ob[:, 7] > 0)).mean()
for env, X in [('train', obs_tr.reshape(-1, 64)), ('target', obs_tg.reshape(-1, 64))]:
    m, mx, fl = compare(orig, C0, X)
    print(f'unit reuse only (c=0), {env}: mean |d arm action| {m:.4f}, max {mx:.3f}, gripper sign flips {fl:.4f}')
for env, obs_, M in [('TRAIN', obs_tr, Mtr), ('TARGET', obs_tg, Mtg)]:
    res = side_effects(CF, obs_, M)
    print(env, 'final gate: phase n | close frac orig -> edit | close->open | open->close | mean |d arm|')
    for k, v in res.items():
        print(f'      {k:12s} n {v[0]:6d} | {v[1]:.2f} -> {v[2]:.2f} | c->o {v[3]:.3f} | o->c {v[4]:.3f} | arm {v[5]:.3f}')
for nm_env, X in [('TARGET carton', Atg), ('TRAIN carton', Atr)]:
    gc = gate_curve(CF, X, hs); g0 = gate_curve(orig, X, hs)
    print(nm_env, 'heights', hs); print('   orig close frac', g0[:, 0].round(2)); print('   final close frac', gc[:, 0].round(2)); print('   final cmd dz   ', gc[:, 1].round(1))
# gate unit values in key recorded situations
def gate_s(o): return o[..., 51] - (Z_FLOOR + TOP_RATIO * (o[..., 9] - Z_FLOOR)) + 0.0114
for env, obs_, M in [('TRAIN', obs_tr, Mtr), ('TARGET', obs_tg, Mtg)]:
    for k in ['hold_rest', 'lifted', 'after_place']:
        s = gate_s(obs_[M[k]]); print(f'{env} {k:12s}: gate variable s (m) pcts [1,50,99] {np.percentile(s, [1, 50, 99]).round(3)}  frac s>0 {np.mean(s > 0):.3f}')
```