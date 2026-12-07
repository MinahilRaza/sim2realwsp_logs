HYPOTHESIS: The target gripper is weak (fingers stall under contact load and cannot hold against the handle), so finger 0 jams against the handle while the policy, reading gripper opening mostly from finger 1, keeps pushing (eps 5, 14) and later under-commands the pull because finger 1 reads "closed on nothing" (ep 1).

Run 88 gives the geometry in the gripper frame. The normal approach is a sideways sweep: in ep0 the handle offset along the finger axis goes 90, 55, 25, 0 mm while the depth stays at 38-46 mm, and the fingers open as the gripper arrives. The frictional jams (target eps 5, 14 and training ep 11) all sit at depth 30-34 mm with a sideways offset of 9-13 mm, so the arm advanced before finger 0 had opened far enough for that offset.

The pinned cases look like the same error made earlier in the sweep. Target ep9 and training eps 9 and 56 sit at depth 32-36 mm with a sideways offset of 27-34 mm, apparently about 1 cm deeper than the normal sweep at that offset, so the still-closed finger 0 is beside or on the handle. If that is right, a depth retreat of about 1 cm would put the gripper back on the normal sweep path, and the same relief rule could cover pinned states too.

That needs checking against the corridor itself. This run bins the successful approaches by sideways offset and reports the depth distribution, finger opening and the policy's commanded action in each bin, then places every pinned onset state in that table. If pinned states are consistently deeper than the 5% quantile of successful approaches at the same sideways offset, extending the relief to pinned states is supported. If successful approaches pass through the same depth, the pinning has another cause and I leave pinned states to the baseline.

```python
import numpy as np
A, B, V, C = 61, 191, 215, 164
h0_tg, h1_tg = out['target'][0], out['target'][1]
h0_tr, h1_tr = out['train'][0], out['train'][1]
# successful approaches, before any contact effect: door closed, handle untouched, both fingers symmetric (no lag), first 80 steps
def approach_mask(obs, succ):
    s = succ.astype(bool)[:, None]
    t = np.arange(500)[None, :]
    lag = -(obs[:, :, 60] + obs[:, :, 61])
    return s & (t < 80) & (np.abs(obs[:, :, 13]) < 0.1) & (obs[:, :, 6] < 0.02) & (np.abs(lag) < 0.002)
m_tr, m_tg = approach_mask(otr, tr['success']), approach_mask(otg, tg['success'])
X = np.concatenate([hl_tr[m_tr], hl_tg[m_tg]]); F0 = np.concatenate([otr[m_tr][:, 60], otg[m_tg][:, 60]])
a_tr_o, a_tg_o = out['train'][4], out['target'][4]
AC = np.concatenate([a_tr_o[m_tr], a_tg_o[m_tg]])
loc = AC[:, :7] @ J  # commanded local displacement (depth x, sideways y, along z), units of the fitted map
print('J columns norms:', np.round(np.linalg.norm(J, axis=0), 2), ' (local command = a[:7] @ J)')
print('successful approaches (train+target), symmetric fingers. By sideways offset y:')
print('  y bin (mm)   n  | depth x: q05  q25  q50  q75  q95 | z: q05 q50 q95 | f0 q50 (mm) | cmd depth, sideways, along (median)')
bins = [(-5, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 36), (36, 45), (45, 60), (60, 90)]
for lo, hi in bins:
    m = (X[:, 1] >= lo) & (X[:, 1] < hi) & (X[:, 0] > 10)
    if m.sum() < 5:
        print('  %3d..%3d  n %d' % (lo, hi, m.sum())); continue
    q = np.quantile(X[m, 0], [0.05, 0.25, 0.5, 0.75, 0.95]); qz = np.quantile(X[m, 2], [0.05, 0.5, 0.95])
    print('  %3d..%3d  %4d | %5.1f %5.1f %5.1f %5.1f %5.1f | %5.1f %5.1f %5.1f | %5.1f | %+6.1f %+6.1f %+6.1f'
          % (lo, hi, m.sum(), *q, *qz, np.median(F0[m]) * 1000, *np.median(loc[m], 0)))

# every pinned onset (detector B on) in both data sets: where is it relative to that corridor?
print('\npinned states (detector B on): first 3 steps of each run')
for nm, obs, hl, h0, succ, a_o in [('target', otg, hl_tg, h0_tg, tg['success'], a_tg_o), ('train', otr, hl_tr, h0_tr, tr['success'], a_tr_o)]:
    gB = h0[:, :, B] > 0
    for e in np.where(gB.any(1))[0]:
        ts = np.where(gB[e])[0]
        t0 = ts[0]
        # depth quantile of corridor at this y
        y = hl[e, t0, 1]
        m = (np.abs(X[:, 1] - y) < 4) & (X[:, 0] > 10)
        q05 = np.quantile(X[m, 0], 0.05) if m.sum() > 10 else np.nan
        frac_deeper = (X[m, 0] < hl[e, t0, 0]).mean() if m.sum() > 10 else np.nan
        c = a_o[e, t0, :7] @ J
        print('  %s ep %2d (success %d): pinned steps %3d (first %3d, last %3d) | onset x %5.1f y %5.1f z %5.1f | f0 %+.4f f1 %+.4f | corridor depth q05 at this y: %5.1f (n %d), share of corridor deeper than this state: %.2f | orig cmd %+.0f %+.0f %+.0f'
              % (nm, e, succ[e], len(ts), t0, ts[-1], hl[e, t0, 0], y, hl[e, t0, 2], obs[e, t0, 60], obs[e, t0, 61], q05, m.sum(), frac_deeper, *c))
```