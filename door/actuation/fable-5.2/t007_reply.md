HYPOTHESIS: The 2-step action delay and the weaker joint tracking (kp about 30 instead of 50) make the arm arrive at and work the handle in a different posture (joints 0-2 and the wrist orientation off by 1-3.7 standard deviations from training at the same handle angle), and in that off-distribution posture the policy's push on joints 0 and 1 collapses, so the handle stalls at about 1.09 rad.

The patching result shows the reduced a[0] and a[1] in the stall are not driven by the door, handle or end-effector position channels (all near zero effect) but by the arm's posture channels: swapping in training values for joint_pos_cos or eef_quat_site each raises a[1] by about 0.6, and joint_vel adds about 0.3. The normalised differences confirm the posture is different: joint positions differ by up to 1.8 sigma and the end-effector quaternion by up to 3.7 sigma, while the end-effector position is within 0.3 sigma. So the arm reaches the same place with a different orientation. I now need to know whether this posture difference is the cause of failure or just a consequence of stalling. I will compare joint postures at fixed handle angles (0.3, 0.6, 0.9, 1.05) across train, target successes and target failures, and look at when during the episode the postures separate. If target successes stay closer to the training posture than target failures do at the same handle angle, the posture drift is causal and the fix must prevent it.

```python
def state_at_handle(D, ep, thr):
    h = np.abs(D['obs'][ep, :, 13])
    if not (h > thr).any(): return None
    t = int(np.argmax(h > thr)); return t, D['obs'][ep, t]

succ_tg = [i for i in range(20) if tg['success'][i]]
fail_tg = [i for i in range(20) if not tg['success'][i] and tr['success'][i]]
print('target successes:', succ_tg); print('target failures (train success):', fail_tg)

for thr in (0.3, 0.6, 0.9, 1.05):
    print(f'\n--- handle angle crosses {thr} ---')
    for label, eps, D in (('train (those 18)', succ_tg + fail_tg, tr), ('target success', succ_tg, tg), ('target failure', fail_tg, tg)):
        S = [state_at_handle(D, e, thr) for e in eps]; S = [s for s in S if s is not None]
        ts = np.array([s[0] for s in S]); O = np.array([s[1] for s in S])
        print(f'{label:18s} n={len(S):2d} t={ts.mean():6.1f}  joint_pos mean {O[:, 14:21].mean(0).round(2)}  std {O[:, 14:21].std(0).round(2)}')
        print(f'{"":18s}       hinge {O[:, 6].mean():.3f}  eef_quat {O[:, 52:56].mean(0).round(2)}  h2e {O[:, 10:13].mean(0).round(3)}  grip {O[:, 60:62].mean(0).round(3)}  jvel {O[:, 35:42].mean(0).round(2)}')

# per-episode posture at handle = 0.9 in target, with outcome
print('\nper-episode target posture at handle 0.9 (joint_pos), train value in brackets for joints 0-2:')
for e in succ_tg + fail_tg:
    s = state_at_handle(tg, e, 0.9); s2 = state_at_handle(tr, e, 0.9)
    print(e, 'S' if tg['success'][e] else 'F', 't=%3d' % s[0], s[1][14:21].round(2), '[', s2[1][14:17].round(2), ']', 'hinge %.3f' % s[1][6], 'h2e', s[1][10:13].round(3))
```