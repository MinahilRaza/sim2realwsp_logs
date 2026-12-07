HYPOTHESIS: The target's 2-step command latency and weaker controller let the arm drift into a different (redundant) joint posture during approach/grasp, reaching the same eef position with joints 0/1/2 rotated much further; in that out-of-distribution posture the policy's output on the shoulder joints collapses, so the handle turn stalls at ~1.1 rad before the latch releases (~1.26 rad).

The eef position at the stall (target step 240: [-0.068, -0.241, 0.948]) is almost identical to the training eef position at the same handle angle (step 140: [-0.074, -0.235, 0.947]), yet joint 0 is 0.55 vs 0.21 rad and joint 1 is 1.01 vs 0.61 rad, so the difference is a null-space posture drift, not a different grasp point. I now want to know when the drift arises (approach, grasp or turn) and whether it is systematic across all 20 target episodes (including the successful ones) versus the 100 training episodes, so I will tabulate the joint posture at reach time and at handle angles 0.3/0.6/1.0, in normalised sigma units relative to the training distribution.

```python
def posture_at(O, cond_fn):
    out = []
    for e in range(O.shape[0]):
        c = cond_fn(O[e]); t = np.argmax(c) if c.any() else None
        out.append(O[e, t, 14:21] if t is not None else np.full(7, np.nan))
    return np.array(out)
conds = {
 'reach(d<0.05)': lambda o: np.linalg.norm(o[:, 10:13], axis=1) < 0.05,
 'handle>0.3': lambda o: o[:, 13] > 0.3,
 'handle>0.6': lambda o: o[:, 13] > 0.6,
 'handle>1.0': lambda o: o[:, 13] > 1.0,
}
for nm, fn in conds.items():
    P_tr = posture_at(O_tr, fn); P_tg = posture_at(O_tg, fn)
    mu = np.nanmean(P_tr, 0); sd = np.nanstd(P_tr, 0)
    z_tg = (P_tg - mu) / sd
    print(nm, ' train mean', mu.round(3), ' sd', sd.round(3))
    print('   target z-scores mean over eps', np.nanmean(z_tg, 0).round(2))
    print('   target z success eps', np.nanmean(z_tg[tg['success']], 0).round(2), ' fail eps', np.nanmean(z_tg[~tg['success']], 0).round(2))
# approach efficiency: distance to handle vs time for ep2
print('dist ep2 train', np.linalg.norm(O_tr[2, :80:5, 10:13], axis=1).round(3))
print('dist ep2 target', np.linalg.norm(O_tg[2, :80:5, 10:13], axis=1).round(3))
```