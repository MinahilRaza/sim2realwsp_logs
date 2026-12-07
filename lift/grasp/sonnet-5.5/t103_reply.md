HYPOTHESIS: Target ep 6 fails for a different reason than the absorbing states: after the early, high close the arm vibrates (large joint_acc) with a near-zero net lift action, a limit cycle through the policy's joint_acc/joint_vel feedback rather than a missing grasp.

The gate edit is saved (the saved weights reproduce the tested network exactly, max difference 0.0) and copied to /work/best_1. The gate does not cover ep 6, which is a target-only failure: closing started about 6 steps earlier than in train, at gz = -1.4 cm, after a finger-cube contact kick at step ~82, and then the fingers hold the cube at gz = -1.1 cm with fs of 47-49 mm while the arm activity is 0.3-0.5 with jv 0.16. I'll compare the train ep 6 hold (which lifts) with the target ep 6 hold: mean signed arm action in steps 110-200 projected on the normal lift direction, the lag-1 autocorrelation of the actions (a 2-step oscillation would show up as a negative value), the joint_acc magnitude, and the per-joint mean actions. This tells whether the arm is pulling up and slipping, or whether the commands cancel.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
F = OBS_FIELDS
def stats(O, A, e, t0, t1, label):
    a = A[e, t0:t1, :7]
    m = a.mean(0)
    proj = m @ lv / np.linalg.norm(lv)
    ac = np.mean([np.corrcoef(a[:-1, j], a[1:, j])[0, 1] for j in range(7) if a[:, j].std() > 1e-6])
    ja = np.linalg.norm(O[e, t0:t1, F['joint_acc']], axis=1).mean()
    jv = np.linalg.norm(O[e, t0:t1, F['joint_vel']], axis=1).mean()
    ez = O[e, t1-1, F['eef_pos']][2] - O[e, t0, F['eef_pos']][2]
    print(f"{label:22s} mean|a| {np.abs(a).mean():.3f}  |mean a| {np.linalg.norm(m):.3f}  proj on lift dir {proj:+.3f}  lag1 autocorr {ac:+.2f}  |ja| {ja:.2f} |jv| {jv:.3f}  eef dz {ez*100:+.2f} cm")
    return m
m1 = stats(TR_O, TR_A, 6, 110, 200, "TRAIN ep6 t110-200")
m2 = stats(TG_O, TG_A, 6, 110, 200, "TARGET ep6 t110-200")
print("lift dir", lv / np.linalg.norm(lv))
print("train mean a", m1); print("target mean a", m2)
# same for target eps that lifted fine (hold phase, 40-120 steps after lift) as reference for lag1 and ja
for e in (1, 2, 4, 9, 12):
    t0 = np.where(TG_O[e, :, 2] > 0.84)[0][0] + 20
    stats(TG_O, TG_A, e, t0, t0 + 80, f"TARGET ep{e} hold")
# a7 sign flips in ep6 target hold
a7 = TG_A[6, 110:200, 7]; print("ep6 target a7: frac<0 %.2f, mean %.2f" % ((a7 < 0).mean(), a7.mean()))
# what would the arm action be if ep6 target obs were replaced by train ep6 obs at same step (swap test) at t=110..200
ao = policy_act(Worig, TG_O[6, 110:200]); ar = policy_act(Worig, TR_O[6, 110:200])
print("orig policy on target-obs: proj", ao[:, :7].mean(0) @ lv / np.linalg.norm(lv), " on train-obs (same t): proj", ar[:, :7].mean(0) @ lv / np.linalg.norm(lv))
for g in ('cube_pos', 'gripper_to_cube_pos', 'joint_vel', 'joint_acc', 'eef_pos', 'gripper_qpos', 'joint_pos'):
    O2 = TG_O[6, 110:200].copy(); sl = F[g]; O2[:, sl] = TR_O[6, 110:200][:, sl]
    a = policy_act(Worig, O2)
    print(f"  swap {g:20s} -> proj on lift dir {a[:, :7].mean(0) @ lv / np.linalg.norm(lv):+.3f}")
```