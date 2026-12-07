HYPOTHESIS: the cube is about three times heavier in the target environment; its larger table friction slows the finger that pushes it, so it is clamped off-centre and the policy reads that as a sideways reach error and presses the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy on an out-of-range tilt reading.

The strength sweeps are monotonic and show each component doing its own job:

- **Finger-midpoint weight:** moves the stall drive from +0.087 to +0.158, +0.221 and +0.273 for weights 0, 0.25, 0.5 and 0.75, with settling heights of 38.4, 43.9, 47.5 and 50.2 mm. I keep 0.5 because it is the geometric value, not a tuned one.
- **Tilt scale:** matters only for the frozen states (+0.029 to +0.092) and the tilted jam (+0.159 to +0.261).
- **Feed-forward:** shifts every closed-hand group by about +0.037 per cube-weight multiple, and nothing in the approach.

The saved edit handles what happens after a bad contact. What it does not touch is why the gripper closes while still too high once a finger has landed on the heavy cube (episode 6 closes at step 84, 25 mm above the cube centre, against step 96 in training). I will find out which readings trigger that early closing by swapping groups of observations between the matched training and target states at the steps where the two gripper commands diverge, in episodes 6, 16 and 18. If the trigger is contact-induced deceleration (joint velocity and acceleration readings), that is a further input pathway to consider; if it is geometry that genuinely differs, there is nothing to correct there.

```python
groups_obs = {'cube_pos': slice(0, 3), 'cube_quat': slice(3, 7), 'g2c': slice(7, 10), 'joint_pos/cos/sin': slice(10, 31), 'joint_vel': slice(31, 38),
              'joint_acc': slice(38, 45), 'eef_pos': slice(45, 48), 'eef_quats': slice(48, 56), 'gripper_qpos': slice(56, 58), 'gripper_qvel': slice(58, 60)}
for ep in (6, 16, 18):
    a7_tr = Ta[ep, 70:100, 7]; a7_tg = Ga[ep, 70:100, 7]
    # first step where obs differ noticeably and where a7 signs differ
    dif = np.abs(To[ep, 70:100] - Go[ep, 70:100]).max(1)
    t_obs = 70 + int(np.argmax(dif > 1e-4)); t_sign = 70 + int(np.argmax(np.sign(a7_tr) != np.sign(a7_tg)))
    print(f'\nepisode {ep}: observations first differ at t={t_obs}; a7 signs first differ at t={t_sign}')
    print('   t        ', ' '.join(f'{t:6d}' for t in range(t_obs - 1, t_obs + 9)))
    print('   a7 train ', ' '.join(f'{Ta[ep,t,7]:+6.2f}' for t in range(t_obs - 1, t_obs + 9)))
    print('   a7 target', ' '.join(f'{Ga[ep,t,7]:+6.2f}' for t in range(t_obs - 1, t_obs + 9)))
    print('   eef z tr ', ' '.join(f'{(To[ep,t,47]-0.8)*1000:6.1f}' for t in range(t_obs - 1, t_obs + 9)))
    print('   eef z tg ', ' '.join(f'{(Go[ep,t,47]-0.8)*1000:6.1f}' for t in range(t_obs - 1, t_obs + 9)))
    print('   cube z tr', ' '.join(f'{(To[ep,t,2]-0.8)*1000:6.1f}' for t in range(t_obs - 1, t_obs + 9)))
    print('   cube z tg', ' '.join(f'{(Go[ep,t,2]-0.8)*1000:6.1f}' for t in range(t_obs - 1, t_obs + 9)))
    print('   tilt tr  ', ' '.join(f'{tilt_deg(To[ep,t]):6.1f}' for t in range(t_obs - 1, t_obs + 9)))
    print('   tilt tg  ', ' '.join(f'{tilt_deg(Go[ep,t]):6.1f}' for t in range(t_obs - 1, t_obs + 9)))
    print('   max|acc| tr', ' '.join(f'{np.abs(To[ep,t,38:45]).max():6.1f}' for t in range(t_obs - 1, t_obs + 9)))
    print('   max|acc| tg', ' '.join(f'{np.abs(Go[ep,t,38:45]).max():6.1f}' for t in range(t_obs - 1, t_obs + 9)))
    t = t_sign
    o_tg = Go[ep, t:t + 1].copy(); o_tr = To[ep, t:t + 1].copy()
    base_tg = policy_act(W, o_tg)[0, 7]; base_tr = policy_act(W, o_tr)[0, 7]
    print(f'   at t={t}: a7 target {base_tg:+.2f}, train {base_tr:+.2f}; a7 of the target state with one group swapped in from the training state:')
    for gname, sl in groups_obs.items():
        o = o_tg.copy(); o[:, sl] = o_tr[:, sl]
        print(f'      {gname:18s}: {policy_act(W, o)[0, 7]:+.2f}   (largest normalised difference in group: {np.abs((o_tg[0, sl] - o_tr[0, sl]) / sd[sl]).max():.2f})')
```