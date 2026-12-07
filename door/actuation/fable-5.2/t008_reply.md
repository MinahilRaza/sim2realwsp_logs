HYPOTHESIS: The 2-step action delay plus the weaker joint tracking (kp about 30 instead of 50) shift the arm's posture during handle turning (joint 0 about +0.08 rad, joint 1 +0.05, joint 2 -0.06, joint 5 +0.06 at equal handle angle), and in door placements that already need the most extreme posture this shift moves the policy into a region where its push on joints 0 and 1 collapses, so the handle stalls near 1.09 rad.

The comparison at fixed handle angles shows the posture shift is causal and graded. At handle angle 0.9, training has joint 0 at 0.15 on average, target successes 0.21, and target failures 0.31; every failing episode has joint 0 at 0.27 or above and joint 1 at 0.62 or above, while every success is below that. The failing episodes are also the ones whose training posture was already at the high end, so the target shift tips them over. The shift is already visible when the handle angle crosses 0.3, so it starts at or before first contact. I now need to see where in the episode the shift is created: during the free-space reach (which would point to the delay and slower response) or during the turn (which would point to force). I will print joint trajectories and actions over time for a matched failing episode, and the posture at first handle contact for all episodes.

```python
ep = 4
print('ep', ep, ' columns: t | train q0 q1 q2 q3 q5 | target q0 q1 q2 q3 q5 | train a0..a6 | target a0..a6')
for t in list(range(0, 130, 6)):
    q1 = tr['obs'][ep, t, 14:21]; q2 = tg['obs'][ep, t, 14:21]
    print(f'{t:3d} |', q1[[0, 1, 2, 3, 5]].round(2), '|', q2[[0, 1, 2, 3, 5]].round(2), '|', tr['actions'][ep, t, :7].round(1), '|', tg['actions'][ep, t, :7].round(1))

# posture when the eef first gets within 3 cm of the handle, and when handle first exceeds 0.05
def first_idx(mask): return int(np.argmax(mask)) if mask.any() else -1
print('\nposture at first d<0.03 (train | target), joints 0,1,2,5 and eef_quat')
for e in succ_tg + fail_tg:
    d1 = np.linalg.norm(tr['obs'][e, :, 10:13], axis=1); d2 = np.linalg.norm(tg['obs'][e, :, 10:13], axis=1)
    t1 = first_idx(d1 < 0.03); t2 = first_idx(d2 < 0.03)
    print(e, 'S' if tg['success'][e] else 'F', f't={t1:3d}', tr['obs'][e, t1, 14:21][[0, 1, 2, 5]].round(2), tr['obs'][e, t1, 52:56].round(2),
          f'| t={t2:3d}', tg['obs'][e, t2, 14:21][[0, 1, 2, 5]].round(2), tg['obs'][e, t2, 52:56].round(2),
          '| door yaw proxy handle-door xy:', (tg['obs'][e, 0, 3:5] - tg['obs'][e, 0, 0:2]).round(3))

# oscillation measure: mean |a[t+1]-a[t]| per action dim, by phase
for name, D in (('train', tr), ('target', tg)):
    da = np.abs(np.diff(D['actions'][:20], axis=1))
    print(name, 'mean |delta a| t<60:', da[:, :60].mean((0, 1)).round(2), ' t 60-200:', da[:, 60:200].mean((0, 1)).round(2))
```