HYPOTHESIS: robot0's gripper command ramp in the target runs at about half speed (fitted r = 0.111 against 0.211 per step; robot1 unchanged at 0.214). Robot0's fingers therefore reach the handle about 6-7 steps later than the policy's state-driven arm schedule assumes; the lift and pull start before robot0's grasp has formed, causing misses, reopen/retry, off-centre grasps and later slips or releases.

The gripper model fits well (RMSE 0.3-0.5 mm). Robot0 in the target has a ramp rate of 0.111 against 0.211 in training, with a similar lag (0.26 against 0.32), and robot1 is identical in both environments. That pins down the environment change: robot0's gripper closes and opens at about 0.53x speed, with no evidence of reduced grip force. I will now write these findings to /work/notes.md. Then I will build the offline check for the fixes: a gripper-only semi-closed loop on recorded target states. The arm and pot trajectory stays as recorded, robot0's finger observations are replaced by the ramp model's prediction under the edited policy's own a[7] commands, and I record when robot0's fingers would reach the handle compared with the lift onset. The check passes for a fix if the predicted contact moves to at least about 3-5 steps before the lift onset, as in training.

```python
notes = """# Notes (task: two-arm pot lift, policy repair)
## Diagnosis (runs 1-29)
- Matched seeds: obs at step 0 identical; first difference at step 1 is ONLY robot0_gripper_qpos/qvel -> change is in robot0's gripper.
- Gripper is sign-driven (same response for a7=0.29 and 0.069). Fitted ramp model c+=r*sign(a), finger target 0.02*(1-c), lag alpha:
  robot0 train r=0.211 a=0.318 | robot0 TARGET r=0.111 a=0.263 | robot1 train 0.213/0.314, target 0.214/0.313.
  => robot0 gripper opens/closes ~0.53x as fast in target (free closing 0.0039 m/step gap vs ~0.007 train). Grip force not reduced (after slip fingers snap shut 0.007/step).
- Policy arm schedule (lift + inward pull) is mostly state-driven, gripper readings gate it only weakly (run 25). Lift starts at same time in both envs,
  so robot0's fingers are still closing (gap 0.03-0.05) when arm moves -> grip site leaves handle (seeds 65,72,53) or grasp loaded off-centre (73,79,56) -> later slip/tilt/release.
- Env-caused failures (train twin succeeds): seeds 53,56,65,72,73,79 (+28 marginal). Seeds 11,14,68 fail in train too.
- Hold phase target: a7<0 in 8.2% of hold steps vs 1.1% train (off-distribution holding states).
- Only feature separating 'still closing' from 'closed on handle' at gap 0.03-0.04 is finger velocity (train grasp gaps 0.022-0.041).
- Counterfactual: robot0 lift drive falls with perceived closing velocity (run 17): v=0 +1.2e-4, v=0.039 -0.3e-4, v=0.06 -1.1e-4.
- a7 pre-activation ramps ~0.09/step before close onset; bias +0.5 gives median 5-6 steps lead (run 27).
## Candidate fixes
- F1 anticipation: b2[7] += delta (~0.5) -> robot0 closes earlier.
- F2 perception: scale W0 cols 67,68 (robot0 finger vel) by k~1.8 -> network sees 'still closing' -> brakes arms.
"""
open('/work/notes.md','w').write(notes)
print('saved notes')
```