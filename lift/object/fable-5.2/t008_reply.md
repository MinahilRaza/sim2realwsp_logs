HYPOTHESIS: The target cube is larger and much heavier (the arm needs about four to five times the holding action on the lifting joints), so the policy's hold, which acts like a proportional height controller, settles about 1 cm lower and the cube hovers at or below the 0.84 m success height in some episodes; a finger collision with the larger cube during descent is a secondary failure.

The hold statistics support a load explanation. With this controller a constant action is needed to resist a constant load, and the time-averaged hold actions on the lifting joints are several times larger in the target: joint 1 goes from -0.028 to -0.120, joint 3 from +0.007 to +0.054, joint 5 from +0.013 to +0.061, with episode-to-episode spread in training of only 0.006-0.010. At the same time the hover is lower (end effector 0.854 against 0.864 m, cube 0.850 against 0.8635 m), and the finger opening alone does not explain it: the training relation between opening and height predicts 0.8596 m for the target openings. So the policy behaves like a spring around a height set point, and a heavier cube pulls the equilibrium down. Next I will quantify the load more carefully with a per-joint model of joint motion per step as a function of action and velocity, fitted separately on free motion, training holds and target holds; the constant term gives the load in action units. I will also measure the policy's own "stiffness" (how much the mean lifting action rises per centimetre of height lost) by binning hold-phase steps by height in both environments. If the two environments share the same action-versus-height curve and differ only in the load offset, the hypothesis is confirmed and the size of the correction is known.

```python
from numpy.linalg import lstsq

def step_data(o, a, mask):
    # mask [E,500] bool for steps t (use t in 0..498)
    dq = o[:, 1:, 10:17] - o[:, :-1, 10:17]
    m = mask[:, :-1] & mask[:, 1:]
    return dq[m], a[:, :-1, :7][m], o[:, :-1, 31:38][m], o[:, :-1][m]

def phase_masks(o, s):
    E = o.shape[0]
    free = np.zeros((E, 500), bool); free[:, 5:65] = True
    dist = np.linalg.norm(o[..., 7:10], axis=-1)
    hold = (s.astype(bool)) & (dist < 0.03)
    hold[:, :150] = False
    return free, hold

free_tr, hold_tr = phase_masks(tr['obs'], tr['is_success'])
free_tg, hold_tg = phase_masks(tg['obs'], tg['is_success'])
# for target also include near-threshold holds (cube held but z slightly < 0.84)
dist_tg = np.linalg.norm(tg['obs'][..., 7:10], axis=-1)
hold_tg2 = (tg['obs'][..., 2] > 0.832) & (dist_tg < 0.03); hold_tg2[:, :150] = False
dist_tr = np.linalg.norm(tr['obs'][..., 7:10], axis=-1)
hold_tr2 = (tr['obs'][..., 2] > 0.832) & (dist_tr < 0.03); hold_tr2[:, :150] = False
print('n steps: free_tr %d hold_tr %d free_tg %d hold_tg %d' % (free_tr.sum(), hold_tr2.sum(), free_tg.sum(), hold_tg2.sum()))

print('per-joint fit dq = alpha*a + beta*qd + gamma ; a_eq = -gamma/alpha (action needed to stand still)')
res = {}
for nm, o, a, mk in [('free_train', tr['obs'], tr['actions'], free_tr), ('free_target', tg['obs'], tg['actions'], free_tg),
                     ('hold_train', tr['obs'], tr['actions'], hold_tr2), ('hold_target', tg['obs'], tg['actions'], hold_tg2)]:
    dq, aa, qd, oo = step_data(o, a, mk)
    row = []
    for j in range(7):
        X = np.stack([aa[:, j], qd[:, j], np.ones(len(dq))], 1)
        c, *_ = lstsq(X, dq[:, j], rcond=None)
        pred = X @ c
        r2 = 1 - ((dq[:, j] - pred) ** 2).sum() / ((dq[:, j] - dq[:, j].mean()) ** 2).sum()
        row.append((c[0], c[1], c[2], -c[2] / c[0], r2))
    res[nm] = np.array(row)
    print(nm)
    print('  alpha ', res[nm][:, 0].round(4)); print('  beta  ', res[nm][:, 1].round(4)); print('  gamma ', res[nm][:, 2].round(5)); print('  a_eq  ', res[nm][:, 3].round(4)); print('  r2    ', res[nm][:, 4].round(3))
print('\nratio a_eq target/train (hold):', (res['hold_target'][:, 3] / res['hold_train'][:, 3]).round(2))

# policy stiffness: mean action vs eef height in hold phase, both envs
def binned(o, a, mk, edges):
    z = o[..., 47][mk]; aa = a[mk]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (z >= lo) & (z < hi)
        out.append([0.5 * (lo + hi), m.sum()] + (list(aa[m][:, [1, 3, 5]].mean(0)) if m.sum() > 30 else [np.nan] * 3))
    return np.array(out)
edges = np.arange(0.840, 0.882, 0.004)
print('\nmean actions (a1, a3, a5) vs eef_z during hold  [z_mid, n, a1, a3, a5]')
print('train:'); print(binned(tr['obs'], tr['actions'], hold_tr2, edges).round(4))
print('target:'); print(binned(tg['obs'], tg['actions'], hold_tg2, edges).round(4))
```