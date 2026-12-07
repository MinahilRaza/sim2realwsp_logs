HYPOTHESIS: The target arm servo is delayed by 2 steps and about half as stiff. Its velocity and acceleration signals come out smaller for the same commands (|joint_vel| about 0.7×, |joint_acc| about 0.5-0.6× at the same distance to the carton). The policy uses these magnitudes as "still travelling, keep the gripper open" cues, so it issues closing commands too early and too often during the approach (32-43% vs 20% of far-approach steps). On top of that, the delayed fast feedback makes those commands oscillate.

The binned approach profile supports the "slow means arrived" misreading. At every distance band the target arm moves more slowly (eef speed 2.6-3.0 vs 3.2-3.5 mm/step, |joint_vel| 0.20-0.23 vs 0.27-0.30, |joint_acc| 0.6-0.9 vs 0.9-1.8), and the gripper is commanded closed more often far from the carton. A calibration of the inputs ("what it reads") follows from the servo change. Per unit applied command, the target produces about 0.6× the acceleration (fitted 0.58-0.68 vs 1.01-1.11) and about 0.7× the sustained velocity (0.117 vs 0.168 rad/s). So multiplying the normalised joint_acc columns by about 1.6 and the joint_vel columns by about 1.4 would let the policy read the commanded motion on the training scale. I'll test this counterfactually on target states, at full strength and at intermediate strengths: does it bring the far-approach closing fraction back to the training level (~0.20), keep closing at the grasp, and how much does it change the joint commands? If the far-approach closing drops to about 0.2-0.25 while closing at the grasp stays above 0.9, the reading calibration addresses the premature-closing part of the failure.

```python
def a7_and_arm(obs, act, pf, Wd, scales):
    f, g, a = a7_stats(obs, act, pf, Wd, scales)
    a0 = np.clip(fwd_x(W, normalize(obs.reshape(-1,64))), -1, 1).reshape(a.shape)
    return f, g, np.abs(a - a0)[..., :7].mean()
print('target states: scale(acc, vel)   far a7>0 | at-grasp a7>0 | mean |da_joints|')
for sa, sv in [(1,1),(1.3,1.2),(1.6,1.4),(1.8,1.4),(1.6,1.0),(1.0,1.4),(2.0,1.8)]:
    f, g, da = a7_and_arm(obs_tg, act_tg, tg['phase_first_step'], W, {'joint_acc':sa, 'joint_vel':sv})
    print(f'   acc x{sa:.1f} vel x{sv:.1f}            {f:.3f} | {g:.3f} | {da:.3f}')
print('train states (should stay sensible):')
for sa, sv in [(1,1),(1.6,1.4)]:
    f, g, da = a7_and_arm(obs_tr[:50], act_tr[:50], tr['phase_first_step'][:50], W, {'joint_acc':sa, 'joint_vel':sv})
    print(f'   acc x{sa:.1f} vel x{sv:.1f}            {f:.3f} | {g:.3f} | {da:.3f}')
```