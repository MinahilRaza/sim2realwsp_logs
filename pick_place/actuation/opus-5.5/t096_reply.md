HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The arm therefore moves at ~0.5–0.7× the training speed. The policy then (1) closes the gripper too early and too high because it reads its low joint_vel as "arriving", and (2) releases the carton with the hand lagging in x, so it lands near or past the compartment's +x edge.

The failure table splits the 9 target failures into two groups:
- Pre-grasp or grasp failures (eps 1, 2, 9, 10, 16, 18): toppled or badly gripped cartons, the problem best_1 targets.
- Transport and release failures (eps 5, 13, 19): ep 5 drops between bins; eps 13 and 19 release near or beyond x = 0.10, and the carton tips out to x ≈ 0.16–0.20.

The release data show the second mode is systematic: target releases happen at carton x 0.102 vs 0.077 in train, and land at x 0.045 vs −0.005, halving the +x margin. Whether an edit can restore the carry path depends on whether the arm is saturated during carry. If so, an output gain cannot help (as in the approach). If not, the 0.5× per-step response of the soft servo is a physical reason to raise joint output gains on the carry pathway. I'll measure per-joint saturation and hand velocity in the carry window (lift onset to release) for matched train and target episodes.

```python
def carry_window_stats(d_, RI):
    sat, vel, nrm = [], [], []
    for row in RI:
        e, tr_ = int(row[0]), int(row[1]); lt = int(d_['phase_first_step'][e, 2])
        if tr_ - lt < 5: continue
        a = d_['actions'][e, lt:tr_, :7]; o = d_['obs'][e, lt:tr_]
        sat.append((np.abs(a) > 0.98).mean(0)); nrm.append(np.abs(a).mean(0))
        v = np.diff(d_['obs'][e, lt:tr_+1, 49:52], axis=0) * 1000
        vel.append(np.r_[v.mean(0), np.linalg.norm(v[:, :2], axis=1).mean(), tr_ - lt])
    return np.mean(sat, 0), np.mean(nrm, 0), np.median(vel, 0)
for nm, d_, RI in [('train', dtr, RI_tr), ('target', dtg, RI_tg)]:
    s_, n_, v_ = carry_window_stats(d_, RI)
    print(nm, 'sat frac/joint', s_.round(2), '\n   mean|a|', n_.round(2), '\n   hand v mm/step (x,y,z,|xy|) & window len', v_.round(2))
```