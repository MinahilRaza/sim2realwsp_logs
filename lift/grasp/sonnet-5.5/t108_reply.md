HYPOTHESIS: The gz < -3 cm threshold is at the boundary where the recorded outcomes change (failures concentrate below it), so coverage of failures and the number of clean lifts touched should show a plateau around -3 cm rather than a sharp dependence on the exact value.

Run 106 shows that a release gate for the frozen tilted holds would be speculative: with the fingers read as open, the original policy keeps a7 at about +0.6 and the arm wakes only weakly (0.23-0.43), and only with an opening-velocity input does a7 turn negative. It would also consume about five more units, which adds approximation error everywhere for a state that occurs in about 5% of target episodes and zero training episodes. I drop it and keep the single gz gate. To check that the threshold is not tuned, I'll sweep it from -2 to -4 cm over all 120 episodes and count, for each value, how many failing and succeeding episodes have steps with a7 > 0 (the only steps the gate changes), how many of those steps are before the first lift (premature closings, where a delay matters) and after it. A broad plateau supports the choice. A steep change would mean the gate depends on the exact threshold.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
def sweep(O, A, S, thr):
    gz = O[:, :, 9] * 100
    act = (gz < thr) & (A[:, :, 7] > 0)
    tt = np.arange(500)[None, :]
    lifted_once = np.maximum.accumulate(O[:, :, 2] > 0.84, axis=1)
    act[:, :10] = False
    touched = act.any(1)
    pre = (act & ~lifted_once).any(1); post = (act & lifted_once).any(1)
    nfail = (S == 0).sum()
    return touched.sum(), int((touched & (S == 0)).sum()), nfail, int(pre.sum()), int(post.sum()), int((touched & (S == 1)).sum()), int(act.sum())
print("thr | TRAIN: touched, failures covered / total failures, pre-lift eps, post-lift eps, successes touched, steps || TARGET: same")
for thr in (-2.0, -2.5, -3.0, -3.5, -4.0, -5.0):
    a = sweep(TR_O, TR_A, TR_S, thr); b = sweep(TG_O, TG_A, TG_S, thr)
    print(f"{thr:5.1f} | {a[0]:3d}, {a[1]}/{a[2]}, pre {a[3]:2d}, post {a[4]:2d}, succ touched {a[5]:2d}, steps {a[6]:5d} || {b[0]:2d}, {b[1]}/{b[2]}, pre {b[3]:2d}, post {b[4]:2d}, succ touched {b[5]:2d}, steps {b[6]:4d}")
# time of first gate activation for failing episodes (leaves how many steps for retry), thr=-3
for nm, O, A, S in (("TRAIN", TR_O, TR_A, TR_S), ("TARGET", TG_O, TG_A, TG_S)):
    gz = O[:, :, 9] * 100
    act = (gz < -3.0) & (A[:, :, 7] > 0); act[:, :10] = False
    out = []
    for e in np.where(S == 0)[0]:
        t = np.where(act[e])[0]
        out.append((int(e), int(t[0]) if len(t) else -1, int(act[e].sum())))
    print(nm, "failing episodes (e, first gate t, gate steps):", out)
    # first activation time relative to episode end, among failures
    ts = [o[1] for o in out if o[1] >= 0]
    print("   steps left for a retry at first activation:", [500 - t for t in ts])
```