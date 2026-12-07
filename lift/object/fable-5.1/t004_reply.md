HYPOTHESIS: the target cube is ~20% larger (half side 2.4-2.5 cm vs 2.0-2.2 cm), so the gripper's learned approach height / finger opening / grasp-detection (from gripper_qpos) no longer matches the object, causing failed or unstable grasps.

The settled cube height shows a half side of 2.38-2.47 cm in the target vs 1.98-2.17 cm in training, with target size ≈ 2.4 cm + 0.5·(train size − 2.0 cm), i.e. the target draws the half side from [2.4, 2.5] cm — a consistently bigger cube (4.8-5.0 cm wide instead of 4.0-4.4 cm). The gripper qpos data suggest the finger opening is q1−q2 (≈0.040 when holding the training cube, ≈0.054 in target successes, ≈0.078 fully open in a target failure). Now I will trace matched episodes (failing target episodes 2, 10, 15 and their training twins) over time — eef height, cube height, gripper-to-cube distance, finger opening, gripper command and reward — to see exactly where the target rollout diverges: whether the fingers collide with the top of the wider cube, whether the policy fails to open wide enough, or whether it never triggers the lift because the fingers do not reach the opening it learned to associate with a grasp. Seeing the divergence at the grasp phase (fingers stopping at ~5 cm instead of ~4 cm and the policy not lifting / reopening) would support the grasp-detection explanation; seeing a collision during descent would support the geometry explanation.

```python
def trace(o, a, r, i, steps):
    for t in steps:
        d = np.linalg.norm(o[i,t,7:10])
        print('t=%3d eefz=%.4f cubez=%.4f d=%.4f dz=%.4f qsum=%.4f a7=%+.2f az_mean=%+.2f r=%.3f' % (
            t, o[i,t,47], o[i,t,2], d, o[i,t,9], o[i,t,56]-o[i,t,57], a[i,t,7], a[i,t,0:7].mean(), r[i,t]))
rtr, rtg = tr['rewards'], tg['rewards']
steps = list(range(0,120,5))+list(range(120,500,40))
print('=== TRAIN ep 2 ==='); trace(otr, atr, rtr, 2, steps)
print('=== TARGET ep 2 ==='); trace(otg, atg, rtg, 2, steps)
```