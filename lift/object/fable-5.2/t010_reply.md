HYPOTHESIS: The target cube is larger and about 4.8 times heavier; the policy regulates hover height with finite-gain feedback (about 11.5 lift-command units per metre, read mainly from joint positions, end-effector z and cube z), so the extra load, together with the wider finger opening the policy reads on the bigger cube, lowers the hover by about 1 cm to the edge of the 0.84 m success height; a finger collision with the larger cube during descent is a secondary failure.

The counterfactual passes show the policy's height feedback clearly: a consistent 1 cm lift of the whole hold state reduces the lift command by 0.116 in both environments, and the response is linear from -10 to +10 mm. The contributions come from joint positions (7.2 per metre), end-effector z (3.0) and cube z (1.45). The lift command needed to stand still is 0.0175 in training and 0.0843 in the target (ratio 4.8), and the policy's mean output on recorded hold states matches these (0.019 and 0.086), so the hold is a load-versus-feedback equilibrium. The load difference divided by the stiffness predicts a sag of 5.8 mm, while 10 mm is observed, so about 4 mm is unexplained. The training data has a relation between wider finger opening and lower hover (-0.33 m per metre of opening), which would give about 4.4 mm for the target's 1.36 cm wider opening. I will test that directly by shifting the gripper finger readings on recorded hold states, and I will also save notes. If narrowing the finger readings on target hold states raises the lift command by roughly 0.05, the second contribution is confirmed as something the policy reads from the gripper inputs.

```python
notes = r"""
# NOTES (kept up to date)

## Diagnosis so far (runs 1-9)
- Target success 17/20 (85%), train 91/100. Recorded actions == policy forward pass (no hidden actuator change).
- Target cube is LARGER: resting half-size 2.38-2.48 cm (train 1.98-2.17). Finger opening in hold 4.9-5.0 cm (train 4.0-4.2), diagonal grasps 6.9 cm.
- Target cube is ~4.8x HEAVIER: per-joint fit dq = alpha*a + beta*qd + gamma (r2>0.99, alpha same in both envs);
  standstill action a_eq in hold: train j1 -0.0252, j3 +0.0105, j5 +0.0125 ; target j1 -0.118, j3 +0.0577, j5 +0.0586.
  Free motion identical in both envs (arm/controller unchanged).
- Jz (d eef_z / d q, regression in hold): [-0.044 -0.536 -0.004 0.262 0.005 0.103 0.008]. Lift command u = Jz . a[0:7].
  u needed to stand still: train 0.0175, target 0.0843.
- Policy height feedback in hold (counterfactual forward passes): du/dz = -11.5 per m for a consistent lift
  (joints -7.2, eef_z -3.0, cube_z -1.45; g2c_z +1.4..1.65). Linear over +-10 mm.
- Hover (steps 300-499, held eps): train cube_z 0.8635+-0.0058, eef_z 0.8640 ; target cube_z 0.8504+-0.0071, eef_z 0.8542.
  Target eps 10, 15 (fail) and 1, 3 (lucky success) hover with cube at ~0.839-0.842 = at the 0.84 threshold. Cube NOT dropped.
- Secondary: finger collides with top of larger cube during descent (ep 2 fail; eps 6, 16, 18 delayed; contact at eef_z~0.857).

## Fix ideas to compare
A gated load feedforward on hold feature (h1 units -> W2), B ungated b2 shift, C input recalibration (b0), D gain scaling W2 rows.
"""
with open('/work/notes.md', 'w') as f:
    f.write(notes)

def lift_mean(Wd, obs):
    out = policy_forward(Wd, obs)[-1]
    a = np.clip(out, -1, 1)
    return (a[:, :7] @ Jz).mean(), a.mean(0)

obs_h_tr = tr['obs'][hold_tr2]; obs_h_tg = tg['obs'][hold_tg2]
print('gripper_qpos in hold: train mean', obs_h_tr[:, 56:58].mean(0).round(4), ' target mean', obs_h_tg[:, 56:58].mean(0).round(4))
print('norm std of qpos inputs:', np.sqrt(NORM['obs_var'][56:58] + NORM['epsilon']).round(5) if isinstance(NORM, dict) else None)

for nm, obs in [('train hold', obs_h_tr), ('target hold', obs_h_tg)]:
    u0, a0 = lift_mean(W, obs)
    print('\n%s baseline u=%.4f a7=%.3f' % (nm, u0, a0[7]))
    for d in [-0.007, -0.0035, 0.0035, 0.007]:
        o = obs.copy(); o[:, 56] += d; o[:, 57] -= d
        u, a = lift_mean(W, o)
        print('  finger half-opening %+0.4f : du %+.4f  (equiv height shift %+.1f mm)  d a1,a3,a5 %s  a7 %.3f' % (d, u - u0, (u - u0) / 11.5 * 1000, (a - a0)[[1, 3, 5]].round(3), a[7]))
    # gripper qvel off? and cube size-like combined change: opening + cube_z
    for d in [-0.0035, 0.0035]:
        o = obs.copy(); o[:, 56] += d; o[:, 57] -= d; o[:, 2] += d
        u, a = lift_mean(W, o)
        print('  opening %+0.4f & cube_z %+0.4f : du %+.4f' % (d, d, u - u0))

# per-episode equilibrium check on target: mean u per held episode vs its hover height
print('\nper target episode: mean lift cmd in hold, hover eef_z, opening')
for e in range(20):
    mk = hold_tg2[e]
    if mk.sum() < 50: continue
    u, a = lift_mean(W, tg['obs'][e][mk])
    print('  ep %2d n=%3d u=%.4f eef_z=%.4f cube_z=%.4f opening=%.4f a7=%.2f' % (e, mk.sum(), u, tg['obs'][e][mk][:, 47].mean(), tg['obs'][e][mk][:, 2].mean(), (tg['obs'][e][mk][:, 56] - tg['obs'][e][mk][:, 57]).mean(), a[7]))
```