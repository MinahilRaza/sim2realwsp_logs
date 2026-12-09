HYPOTHESIS: Besides the ±0.15 velocity cap and the extra delay, the target robot holds its body level. In training it is pitched nose-up by about 5° (projected_gravity x ≈ -0.09) and its forearm sits about 7 cm higher on the box (ee_to_box z 0.161 vs 0.087). A body-pose override in the target controller likely changes how the forearm contacts the box.

Large raw outputs are normal for this policy: training raw |a| percentiles are just as large, so they are not target-specific. The observation comparison shows several systematic differences. projected_gravity x is -0.090±0.023 in training and 0.004±0.005 in the target. The forearm point relative to the box centre is 0.161±0.098 m above it in training versus 0.087±0.025 in the target. The training box tilts noticeably (box_rot zz 0.931±0.24) while the target box stays upright (0.996). Mean lateral velocity and yaw rate are strongly biased in training (vy -0.198, wz +0.211: orbiting) but near zero in the target. Next I will inspect the body-pose path in the target logs (pose_target, pose_smoothed, body_override, sdk_sent_pose, base_height) and compare base height and pitch with training. If body_override zeroes the pitch and height offset that the arm-control network asks for, the target has a body-pose difference that lowers and re-angles the forearm.

```python
for k in [5,15]:
    c=C[k]
    for base in ['wrapper_out.pose_target','wrapper_out.pose_smoothed','body_override','sdk_sent_pose']:
        a=arr(c,base,3); print(k, base, 'mean', np.nanmean(a,0).round(3), 'std', np.nanstd(a,0).round(3), 'min',np.nanmin(a,0).round(3),'max',np.nanmax(a,0).round(3))
    print(k,'sdk_sent_height_offset', np.nanmean(c['sdk_sent_height_offset']).round(3), np.nanstd(c['sdk_sent_height_offset']).round(3))
    print(k,'base_height', c['base_height'].mean().round(3), c['base_height'].std().round(3))
    q=arr(c,'quat_wxyz',4)
    # pitch from quaternion
    w,x,y,z=q.T; pitch=np.arcsin(np.clip(2*(w*y-z*x),-1,1)); roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
    print(k,'pitch mean', pitch.mean().round(3), 'roll', roll.mean().round(3))
    print(k,'arm_locked', c['arm_locked'].mean(), 'arm_hold', c['arm_hold'].mean())
# training: mid_out (12) - what are its components? stats
mo = flat(tr,'mid_out',100)
print('train mid_out mean', mo.mean(0).round(3)); print('std', mo.std(0).round(3))
mo_t = np.concatenate([arr(c,'low.policy.s.out.action',12) for c in C])
print('targ low out mean', mo_t.mean(0).round(3)); print('std', mo_t.std(0).round(3))
```