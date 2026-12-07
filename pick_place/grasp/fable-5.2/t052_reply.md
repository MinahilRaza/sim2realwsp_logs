HYPOTHESIS: The target gripper actuates roughly 3-4x slower than in training (finger command integrator step about 0.05-0.06 instead of 0.2); the policy's width regulator and close command are timed for the fast gripper, so at the arm reversal the fingers are still well above carton width, the lifting hand tips the carton, and the release is late for the same reason.

The model fit timed out (the pure-Python simulation inside the optimiser was too slow) and the kernel restarted, so all variables are gone. Before anything else I will write the findings of runs 41-50 into the notes so they survive, then rebuild the basic state: data, the original weights, cached pre-activations for every step, and the per-episode event table (close command, arm reversal, openings). I will keep the rebuild lean and vectorised so later runs stay fast. Nothing in this run tests the hypothesis; it restores the working state.

```python
import numpy as np, pandas as pd, time
np.set_printoptions(precision=3, suppress=True, linewidth=200)
with open('/work/notes.md', 'a') as f:
    f.write('''
## Runs 41-50 (after restart 1)
- Step traces (seeds 0,18 matched): close cmd at same step; train opening 80->53mm in 6 steps, pads touch as arm reverses;
  target opening still 71mm at reversal, reaches 52mm 8-10 steps later; hand has risen+shifted, carton tilts 13-20deg then falls.
- TRAIN: opening at arm reversal == grasp opening (median gap 0.5mm). Grasp openings 37-55mm (median 46). Lead close->reversal 5 steps.
- TARGET: held episodes had lead 12-21 steps (close cmd came while hand still 12-15 steps above grasp height: seeds 1,4,5,11,12,13,17);
  failures lead 2-7 steps, opening 54-71mm at reversal. Pre-closing to 56mm alone is NOT enough (seeds 14,10,22 failed).
- Arm reversal (a1,a3 sign flip) attribution: seeded by grip_qvel onset (-1.7,-1.9 on a1+a3 in train first 2 steps; -0.5/step target)
  and by reaching the bottom (palm bumps carton top, joint_acc); then self-reinforcing via joint_vel (-1..-4 per step). Not by finger position.
- a7 pre-activation vs steps-before-reversal k (train median): -0.9 plateau (k>=28), -0.5 (k=16), -0.2 (12), 0.06 (10), 0.6 (8), 1.4 (4), 4.5 (0).
  Hand height above lowest point: 34mm at k=15, 27 (12), 20 (9), 10 (6). Descent ~2.5-3.5 mm/step.
- Width regulator: a7 drops ~0.05 per mm of closing. Set point (opening where a7=0), train median: 80 (k>=16), 74 (12), 68 (10), 62 (8), 54 (6), 32 (4);
  p10..p90 spread huge (k=8: 32..80mm). Offset +0.3 lowers set point 6mm, +1.0 by 20mm.
- Target free closing speed 40.8 mm/s = 2.04 mm/step opening (=> integrator step ~0.051 if exact tracking; 1st-order-lag model fits only to 1.2-1.9mm).
- Needed: fingers must start closing ~16 steps before reversal (80->46mm at 2 mm/step = 17 steps) instead of ~5-6.
- Run 51 timed out (python-loop optimiser) -> kernel restart. Keep simulations vectorised / small.
''')
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
W = {n: load_original(n) for n in NAMES}
def pre_out(Wd, o):
    x, pre0, h0, pre1, h1, out = policy_forward(Wd, o)
    return np.asarray(h1) @ np.asarray(Wd['W2']).T + np.asarray(Wd['b2'])
def h1_of(Wd, o):
    return np.asarray(policy_forward(Wd, o)[4])
t0 = time.time()
D = {}
for name, d in [('tr', tr), ('tg', tg)]:
    obs = np.asarray(d['obs'], dtype=np.float64); E = obs.shape[0]
    H1 = h1_of(W, obs.reshape(-1, 64)).reshape(E, 500, 256)
    PRE = H1 @ np.asarray(W['W2']).T + np.asarray(W['b2'])
    D[name] = dict(obs=obs, H1=H1, PRE=PRE, act=np.asarray(d['actions']), seed=np.asarray(d['seed']), succ=np.asarray(d['success']),
                   ph=np.asarray(d['phases']), pf=np.asarray(d['phase_first_step']), width=1000*(obs[:, :, 60] - obs[:, :, 61]))
print('forward passes cached in %.1f s' % (time.time() - t0))
def lift_stats(dd):
    rows = []
    for e in range(dd['obs'].shape[0]):
        o = dd['obs'][e]; pre = dd['PRE'][e]; width = dd['width'][e]
        tf = -1
        for t in range(20, 300):
            if pre[t, 1] < -1 and (pre[t:t+3, 1] < 0).all() and o[t, 51] < 0.96:
                tf = t; break
        tcl = -1
        if tf > 0:
            t = tf
            while t > 0 and pre[t, 7] > 0: t -= 1
            tcl = t + 1
        g = dd['ph'][e, :, 1]
        gw = np.median(width[np.where(g)[0][:10]]) if g.any() else np.nan
        # open command: first run of >=4 open commands at least 8 steps after the reversal
        to = -1
        if tf > 0:
            for t in range(tf + 8, 496):
                if (pre[t:t+4, 7] < 0).all(): to = t; break
        rows.append(dict(ep=e, seed=int(dd['seed'][e]), succ=bool(dd['succ'][e]), mx=o[0, 7], my=o[0, 8], t_close=tcl, t_rev=tf, t_open=to,
                         w_close=width[tcl] if tcl >= 0 else np.nan, w_rev=width[tf] if tf >= 0 else np.nan, grasp_w=gw,
                         held=bool(g[tf+8:tf+20].mean() > 0.5) if tf >= 0 else False))
    return pd.DataFrame(rows)
ls_tr = lift_stats(D['tr']); ls_tg = lift_stats(D['tg'])
print(ls_tg.round(1).to_string())
print(ls_tr[['t_close', 't_rev', 't_open', 'w_close', 'w_rev', 'grasp_w']].describe().round(1).to_string())
```