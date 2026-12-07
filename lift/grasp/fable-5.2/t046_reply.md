HYPOTHESIS: the cube is heavier in the target environment; the extra weight (i) loads the arm while the cube is held, so the policy's own height feedback settles lower, and (ii) makes the cube harder to push aside or pull free, so sloppy grasps that self-correct in training (cube slips out, gripper re-opens, re-approach) instead stall as quiet fixed points with the cube pinched and one edge on the table.

The traces show three target-only failure mechanisms, all starting at or after first contact:

- **Episode 6:** a finger lands on the cube's corner (14 mm sideways offset). The heavier cube does not get pushed aside, so the gripper closes 11 mm above the cube centre and then hovers at 24–31 mm cube height, never reaching 40 mm.
- **Episodes 16 and 18:** the cube is pinched at 25–35° tilt with an edge on the table. In training the same grasp lifts, slips out within about 30 steps and is re-grasped. In the target it sits for 300–400 steps with constant actions (a1 about +0.2, a7 about +0.8) before releasing – too late in episode 16.
- **Normal holds:** these droop (episode 1 drops from 57 to 43 mm).

To evaluate fixes without a simulator I need a quantitative offline model of where the hold settles. I will fit the arm kinematics from data (gripper position from joint angles), build counterfactual states with the same grasp at different heights, and compute the policy's commanded vertical speed against height. The equilibrium is where this equals the speed needed to cancel the load: zero in training, about +0.09 mm/step in the target. This should reproduce the observed training and target hold heights if the hypothesis is right. First I save notes, then fit and validate the kinematic model.

```python
notes = r"""
# NOTES (rewritten at run 46; earlier notes were lost)

## Data facts
- train 100 eps: success 0.91 (first 20: 0.95). target 20 eps: success 0.85 (fails: ep 6, 15, 16). Returns: train 395, target 356.
- Matched episodes identical (to 0.1 mm) until first contact with the cube (~t=80-90). Free-space arm response identical (residual 0).
- helper defs: opening(O) = (O[56]-O[57])*1000 mm ; tilt_deg(O) from quat x,y ; hold_mask.

## Diagnosis (runs 41-45)
- TARGET CUBE IS HEAVIER. Evidence: response model dq = B[a, qd, qdd, 1] fitted on TRAIN hold steps (R2~1) leaves a consistent residual
  on TARGET hold steps in every episode: j1 +0.126 mrad/step, j3 -0.065, j5 -0.056 (train per-episode sd 0.004-0.007);
  equivalent action offset (+0.050, -0.026, -0.023) on (a1, a3, a5); eef sag residual -0.088 mm/step. Free space residual = 0.
- Policy compensates only by sitting lower: target hold mean a1 -0.085 vs -0.033 train, a3 +0.022 vs -0.001, a5 +0.036 vs +0.014;
  hold cube z ~59.5 vs 62.4 mm (above table) on average, and droops over time (ep1: 57 -> 43 mm; ep2 44 mm at end). Success needs > 40 mm.
- Cube also tilts/slides in the fingers faster (ep1 tilt 16.6 deg vs 5.3 at end).
- Failure mechanisms in target:
  * ep6: finger lands on cube corner (y offset 14 mm), heavy cube not pushed aside -> closes 11 mm above cube centre -> stalls at cube z 24-31 mm (a1 +0.3..0.8, i.e. pushing down, a3 -0.4).
  * ep16, ep18: cube pinched tilted 25-35 deg with an edge on table (cube z ~27 mm). Train twin: lifts, cube slips out by t~120-140, gripper shuts (opening ~2 mm), re-opens, re-grasps, success at t~195.
    Target: quiet fixed point for 300-400 steps (a1 ~ +0.2, a3 ~ +0.15, a5 ~ -0.1, a7 ~ +0.8); releases at t~400 (ep18 -> success at 421) or t~499 (ep16 -> fail).
  * ep15: cube tipped 90 deg, gripper closed (1 mm) 5 cm above cube, frozen. Same frozen state occurs in TRAIN failures (eps 8, 22, 57, 65, 84, 86, 89 = 7 of 9 train failures).
  * ep0, ep8: cube dropped mid-hold and re-grasped (a7 hovering near 0 at the time).
- Run 40 (before restart): scaling the cube-tilt reading (W0 columns for cube_quat x,y = obs 3,4) by 0.5/0.25/0 un-freezes the frozen states (arm starts moving, |arm a| 0.01 -> 0.3-0.8)
  with small side effects on normal states (approach: none; hold: d|arm| 0.02-0.05, a7 sign flips 1-5%). Jam states ep16/18 change only slightly (a1 -0.16 / +0.03 at x0).

## Sign conventions learned
- Lifting = a1 negative, a5 negative (ep6 train t=105-115). a1 positive = lean forward/down.
- action gain: ~2.5 mrad joint displacement per unit action per step (hold fit).

## Plan
- Build offline equilibrium model: kinematics fit (eef from joints), counterfactual same-grasp states at different heights, policy's commanded vertical speed vs height;
  equilibrium where v_cmd = 0 (train) or +0.088 mm/step (target). Use to evaluate candidate edits.
- Candidate fixes: (A) feed-forward load compensation on a1,a3,a5 gated by the policy's own 'cube held' units; (B) input reading shift of cube height; (C) gain on arm rows; (D) tilt-reading scale for frozen states; gripper firmness.
"""
open('/work/notes.md', 'w').write(notes)

# ---- kinematic model: eef_pos (and quats) from joint_pos, quadratic features, fitted on all data ----
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
allO = np.concatenate([To.reshape(-1, 60), Go.reshape(-1, 60)])
rng = np.random.RandomState(0)
idx = rng.permutation(len(allO)); tr_i, te_i = idx[:45000], idx[45000:]
poly = PolynomialFeatures(3, include_bias=True)
Q = allO[:, 10:17]
P = poly.fit_transform(Q)
kin = Ridge(alpha=1e-6, fit_intercept=False).fit(P[tr_i], allO[tr_i][:, 45:56])
pred = kin.predict(P[te_i])
err = pred - allO[te_i][:, 45:56]
print('kinematic fit held-out abs error: eef pos mm', (np.abs(err[:, :3]).mean(0) * 1000).round(3), 'max', (np.abs(err[:, :3]).max(0) * 1000).round(2))
print('   eef_quat abs err', np.abs(err[:, 3:7]).mean(0).round(4), ' eef_quat_site', np.abs(err[:, 7:11]).mean(0).round(4))
# error specifically on hold states
hold_idx_tr = np.argwhere(mtr)
Oh = To[hold_idx_tr[:, 0], hold_idx_tr[:, 1]]
e2 = kin.predict(poly.transform(Oh[:, 10:17])) - Oh[:, 45:56]
print('hold states: eef pos abs err mm', (np.abs(e2[:, :3]).mean(0) * 1000).round(3), 'max', (np.abs(e2[:, :3]).max(0) * 1000).round(2), '| quat err', np.abs(e2[:, 3:]).mean(0).round(4))

def fk(q):
    return kin.predict(poly.transform(np.atleast_2d(q)))
def jac(q, eps=1e-4):
    q = np.asarray(q, float)
    J = np.zeros((11, 7))
    for j in range(7):
        d = np.zeros(7); d[j] = eps
        J[:, j] = (fk(q + d) - fk(q - d))[0] / (2 * eps)
    return J
J0 = jac(Oh[0, 10:17])
print('example Jacobian d eef_pos / d q (m/rad):'); print(J0[:3].round(3))
print('gripper_to_cube consistency: cube_pos - eef_pos vs obs g2c, max abs diff mm:', (np.abs((allO[:, 0:3] - allO[:, 45:48]) - allO[:, 7:10]).max() * 1000).round(4))
```