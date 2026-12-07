HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handles 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy's descent, gripper-closing and hold heights are referenced mostly to its own joint angles, so the open gripper comes down on the raised, wider rim and stalls there, and lifts end with too little clearance.

The eef_quat field matches the kinematic model's orientation (difference below 0.0006, same sign almost always), so it can be rebuilt from joint angles. The eef_quat_site field is a different quaternion: it is not ±eef_quat, it keeps w ≥ 0, and for robot1 its x component jumps between about -1 and +1, so it is probably the same orientation expressed with a fixed extra rotation and a sign convention that flips when w crosses zero. I need that relation to rebuild observations in the free-space predictor, so I will solve for the fixed rotation between the two quaternion fields and check that it is constant. Then I will assemble the predictor and validate it by replaying the original policy from recorded initial states and comparing with the recorded gripper paths in both environments. Agreement within a few millimetres up to first contact would make it usable; a larger error would mean I can only trust single-step checks.

```python
# relation between eef_quat and eef_quat_site
for r in (0, 1):
    Re = quat_to_mat(obs_tr[:, ::7, F[f'robot{r}_eef_quat']]); Rs = quat_to_mat(obs_tr[:, ::7, F[f'robot{r}_eef_quat_site']])
    Rc_right = np.einsum('...ji,...jk->...ik', Re, Rs); Rc_left = np.einsum('...ij,...kj->...ik', Rs, Re)
    print(f'robot{r}: right-multiplied candidate Re^T Rs: mean\n', Rc_right.reshape(-1, 3, 3).mean(0).round(4), ' std max', Rc_right.reshape(-1, 3, 3).std(0).max())
    print('   left-multiplied candidate Rs Re^T: std max', Rc_left.reshape(-1, 3, 3).std(0).max(), '\n', Rc_left.reshape(-1, 3, 3).mean(0).round(4))
```