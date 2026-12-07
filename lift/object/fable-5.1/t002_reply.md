HYPOTHESIS: unknown (target differs already at step 0 in cube_pos by up to 4 mm, suggesting a changed cube geometry or placement, e.g. cube size/height)

The target success rate is 0.85 vs 0.91 in training, so the failure is not catastrophic but several matched episodes (1, 2, 10, 18) have much lower returns in the target. The only initial-observation difference is in cube_pos (and hence gripper_to_cube_pos), up to 4 mm, while arm state is identical — so the cube itself (size, or its resting height/position) is what differs. I will now look at which component of cube_pos differs (z would indicate a different cube size since the centre rests at table + half side), and then trace the matched trajectories over time to see when the target rollout diverges and what happens (e.g. grasp slipping, cube pushed away). A consistent z offset would confirm a cube-size change; an x/y offset would suggest a placement/observation shift.

```python
print('initial cube_pos train vs target (first 20 eps):')
for i in range(20):
    print(i, otr[i,0,0:3].round(4), otg[i,0,0:3].round(4), (otg[i,0,0:3]-otr[i,0,0:3]).round(4), 'succ', tr['success'][i], tg['success'][i])
# cube z at step 0 across all train eps
print('train cube z0 range', otr[:,0,2].min(), otr[:,0,2].max())
print('target cube z0 range', otg[:,0,2].min(), otg[:,0,2].max())
```