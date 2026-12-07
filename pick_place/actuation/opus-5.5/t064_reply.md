HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. The policy's joint_vel-based cues (keep the gripper open while travelling, arm damping) are miscalibrated, which drives the pre-grasp narrowing and toppling. Carry-stage losses come from the slower arm reaching the policy's position-triggered release point (carton y ≈ 0.13–0.15) before x has converged.

The open-loop check shows the release is essentially position-triggered. In target ep 13, a7 crosses zero at carton y ≈ 0.14 for every candidate; vel scaling shifts it by at most one step. Ep 19 behaves the same, and the ep 18 drop is also a policy release at y ≈ 0.05, only slightly delayed by the edits. So the joint_vel recalibration helps the approach but not carry-stage failures. Whether carry needs its own fix depends on how systematic the x lag is. I will measure, for every recorded train and target episode that lifts, the carton x and y at the release step and the final carton x, plus where the carton was when first grasped compared with its start position. If target releases happen at systematically larger x than train, the lag is general and worth fixing. If only ep 13 is off, because the carton was pushed in +x before grasping, it is a downstream consequence of the approach problem the recalibration already targets.

```python
def release_xy(obs, ph, n):
    out = []
    for e in range(n):
        gs = ph[e, :, 1]; lifted = np.cumsum(ph[e, :, 2]) > 0
        off = np.where((~gs[1:]) & gs[:-1] & lifted[:-1])[0]
        g0 = np.argmax(gs) if gs.any() else -1
        if len(off) == 0 or g0 < 0: out.append([np.nan] * 7); continue
        t = off[0] + 1
        out.append([obs[e, t, 7], obs[e, t, 8], obs[e, -1, 7], obs[e, -1, 8], obs[e, g0, 7] - obs[e, 0, 7], obs[e, g0, 8] - obs[e, 0, 8],
                    (obs[e, t, 7] - obs[e, t - 4, 7]) / 4])
    return np.array(out)
rx_tg = release_xy(obs_tg, ph_tg, 20); rx_tr = release_xy(obs_tr, ph_tr, 100)
for nm_, rx, succ in [('target', rx_tg, tg['success']), ('train', rx_tr, tr['success'])]:
    v = ~np.isnan(rx[:, 0])
    print('%s: n=%d release x median %.3f [10-90%%: %.3f %.3f]  y median %.3f | final x out of range (>0.10): %d | carton shift at grasp |dx|,|dy| median %.3f %.3f | x vel at release %.4f m/step' % (
        nm_, v.sum(), np.median(rx[v, 0]), np.percentile(rx[v, 0], 10), np.percentile(rx[v, 0], 90), np.median(rx[v, 1]),
        int((rx[v, 2] > 0.10).sum()), np.median(np.abs(rx[v, 4])), np.median(np.abs(rx[v, 5])), np.median(rx[v, 6])))
print('target per ep: rel x, rel y, final x, final y, grasp shift dx, dy, vx, success')
print(np.c_[np.round(rx_tg, 3), tg['success']])
print('matched train first 20 release x:', np.round(rx_tr[:20, 0], 3))
```