HYPOTHESIS: The main target difference is the ±0.15 per-component velocity cap (direction distortion, fixed by Fix A) plus a longer base lag. A secondary difference is that the mocap box frame in the target is tilted by a constant ~5.5° relative to the real box, so the policy reads a slightly wrong box orientation (box_rot).

The box's world-frame tilt is 5.1-5.8° in every rollout, and its direction is fixed in the box frame: world z in box coordinates ≈ (-0.04, -0.09, 0.995) with std ≈ 0.01. That is impossible for a rigid box sliding on flat ground, so it is almost certainly a mocap rigid-body misalignment. It perturbs the actions modestly (mean |Δa| up to 0.024, p90 up to 0.07). Because box_rot_true = box_rot_obs · R_offᵀ is linear in the observed matrix entries, the correction can be folded exactly into W0's box_rot columns. Before deciding, I will check whether the mocap origin is also offset from the box centre: box_pos z should be ≈ 0.331 m, half of 0.662. I will also estimate R_off across all 16 rollouts. If z ≈ 0.33, only the rotation needs correcting. A z offset would point to a misaligned rigid-body definition that may also shift x/y, which I cannot verify.

```python
allz=[]; allv=[]
for k in range(16):
    p=P[k]; Rb=q2R(arr(p,'box_quat_xyzw',4)); allv.append(Rb[:,2,:]); allz.append(p['box_pos[2]'].values)
allv=np.concatenate(allv); allz=np.concatenate(allz)
print('box_pos z: mean %.3f std %.3f p1 %.3f p99 %.3f'%(allz.mean(), allz.std(), *np.percentile(allz,[1,99])))
print('robot_pos z mean %.3f'%np.concatenate([P[k]['robot_pos[2]'].values for k in range(16)]).mean())
n=allv.mean(0); n/=np.linalg.norm(n); print('world z in mocap-box frame (mean over all target steps):', n.round(4), ' tilt deg %.2f'%np.rad2deg(np.arccos(n[2])))
print('per-rollout:', np.array([np.nanmean(v,0) for v in np.split(allv, np.cumsum([len(P[k]) for k in range(16)])[:-1])]).round(3)[:,:2].tolist())
```