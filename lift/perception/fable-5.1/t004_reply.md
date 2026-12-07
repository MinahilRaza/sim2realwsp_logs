HYPOTHESIS: in the target environment the cube position observation (cube_pos and gripper_to_cube_pos) is corrupted — a systematic ~+1 cm bias in x plus random noise of several mm — while the physical cube is unchanged (identical quaternion, same initial state).

The cube quaternion is bit-identical between matched episodes but cube_pos differs: x is shifted by roughly +1 cm in every episode, and z (which should be 0.830-0.832 for a cube dropped from the 1 cm placement offset) scatters from 0.823 to 0.837, which is physically impossible for a resting cube. This points to a corrupted cube-position sensor rather than a different cube. I will now check whether the corruption is noise (fluctuating frame to frame while the cube rests on the table), a constant bias, or both, in both cube_pos and gripper_to_cube_pos, and whether eef_pos stays clean (gripper_to_cube_pos − (cube_pos − eef_pos) should be zero if all are consistent). Frame-to-frame scatter in target but not training would confirm sensor noise.

```python
# cube at rest during steps 10-60 (before contact) -> std over time of observed cube pos
for name, O in [('train', obs_tr[:20]), ('target', obs_tg)]:
    seg = O[:, 10:60, :]
    print(name, 'std over time of cube_pos xyz (mean over eps):', seg[:,:,0:3].std(axis=1).mean(axis=0),
          '| of eef_pos:', seg[:,:,45:48].std(axis=1).mean(axis=0))
    # consistency: gripper_to_cube = cube_pos - eef_pos ?
    resid = O[:,:,7:10] - (O[:,:,0:3] - O[:,:,45:48])
    print(name, 'residual g2c - (cube - eef): mean', resid.mean(axis=(0,1)), 'max abs', np.abs(resid).max())
# bias: mean difference target - train of cube pos in steps 10-60 (cube at rest in both, same true pos)
d = obs_tg[:,10:60,0:3] - obs_tr[:20,10:60,0:3]
print('target-train cube_pos diff, per-episode mean (x,y,z):'); print(d.mean(axis=1))
print('overall mean', d.mean(axis=(0,1)), 'std of per-step diff within ep', d.std(axis=1).mean(axis=0))
# lag structure: autocorrelation of noise
n = obs_tg[:,10:60,0] - obs_tg[:,10:60,0].mean(axis=1,keepdims=True)
print('lag-1 autocorr of x noise:', np.mean([np.corrcoef(n[e,:-1], n[e,1:])[0,1] for e in range(20)]))
```