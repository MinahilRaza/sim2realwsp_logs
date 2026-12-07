HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. This miscalibrates the policy's joint_vel readings (its "still travelling → keep the gripper open" cue and arm feedback), and with the delay its tentative closing pulses become near-full closes. Repeated narrow-finger pulses while the hand descends onto the carton (eps 10 and 16 closed to 6–37 mm at rel z 8–10 cm, then toppled the carton) or while it is laterally off (ep 1: 43 mm at 3.8 cm offset) cause most target failures. Ep 18 is a weak pinch grasp that dropped.

The traces show the failures come from the fingers being narrow while the fingertips pass the carton top or sit beside it, not from the first pulse alone. Successful target episodes with early pulses reopened before descending further. So the right criterion is the opening when the hand first descends past the carton top (rel z crossing 8 cm), together with lateral offset. I will compute this on the recorded rollouts (train and target) and check whether a narrow opening at that crossing predicts toppling and failure. If it does, I will use the same crossing criterion in the closed-loop probe to rank the vel-scale candidates. That would answer whether the extra gripper benefit of ×1.6–1.9 outweighs their worse lateral alignment.

```python
def cross_top(obs, ph, n, z_top=8.0):
    out = []
    for e in range(n):
        op = opening(obs[e]); relz = (obs[e, :, 51] - obs[e, :, 9]) * 100
        lat = np.linalg.norm(obs[e, :, 49:51] - obs[e, :, 7:9], axis=1) * 100
        tl = np.array([tiltdeg(obs[e, t]) for t in range(500)])
        g0 = np.argmax(ph[e, :, 1]) if ph[e, :, 1].any() else 500
        # first step relz<z_top while lateral < 4 (hand over carton) and carton still upright
        cand = np.where((relz[:g0+1] < z_top) & (lat[:g0+1] < 4.0))[0] if g0 < 500 else np.where((relz < z_top) & (lat < 4.0))[0]
        if len(cand) == 0: out.append([np.nan] * 5); continue
        t = cand[0]
        out.append([t, op[max(t-2, 0):t+3].min(), lat[t], tl[t:t+40].max(), tl[:t].max()])
    return np.array(out)
ct_tg = cross_top(obs_tg, ph_tg, 20); ct_tr = cross_top(obs_tr, ph_tr, 100)
for nm_, ct, succ in [('target', ct_tg, tg['success']), ('train', ct_tr, tr['success'])]:
    v = ~np.isnan(ct[:, 0])
    narrow = v & (ct[:, 1] < 55)
    wide = v & (ct[:, 1] >= 55)
    print('%s: crossed %d/%d | narrow(<55) n=%d succ %.2f topple40 %.2f | wide n=%d succ %.2f topple40 %.2f' % (
        nm_, v.sum(), len(ct), narrow.sum(), succ[narrow].mean() if narrow.any() else np.nan, (ct[narrow, 3] > 30).mean() if narrow.any() else np.nan,
        wide.sum(), succ[wide].mean(), (ct[wide, 3] > 30).mean()))
    for thr in [50, 60, 65]:
        nn = v & (ct[:, 1] < thr)
        print('   thr %d: narrow n=%d succ %.2f topple %.2f | wide n=%d succ %.2f topple %.2f' % (thr, nn.sum(), succ[nn].mean() if nn.any() else np.nan,
              (ct[nn, 3] > 30).mean() if nn.any() else np.nan, (v & ~nn).sum(), succ[v & ~nn].mean(), (ct[v & ~nn, 3] > 30).mean()))
print('target t, minopen@cross, lat, tilt after, tilt before, success:\n', np.c_[ct_tg.round(1), tg['success']])
```