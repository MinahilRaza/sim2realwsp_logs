HYPOTHESIS: the target environment has a faulty pot-position sensor. Every pot-derived position input (pot_pos, handle0/1_xpos, gripper0/1_to_handle0/1) carries a constant bias of about +9.8 mm in x plus white Gaussian noise of about 3 mm per axis at every step (identical for all those fields). The policy reacts to this corrupted handle information and fails, mostly in robot0's grasp.

The x bias is the same in every episode (9.8 ± 0.9 mm, which matches the sampling error), y and z have no bias, and the within-episode sd is about 2.7 mm per axis. The second-difference analysis shows the noise lasts the whole episode (σ ≈ 7.3/√6 ≈ 3.0 mm) and does not affect pot_quat or the robot's own state. Since matched seeds have the same true initial state, the bias is a sensor offset, not a real pot shift. Next I will see how big this corruption is in the network's normalised input units: per-field obs_var, and the change in x for 3 mm and 10 mm. I will also measure how much the policy's actions change when I add the target-style corruption to training observations. That will show whether the network is very sensitive to these inputs, and in which action dimensions (e.g. grippers).

```python
mean = NORM['obs_mean'] if 'obs_mean' in NORM else None
print(NORM.keys() if hasattr(NORM,'keys') else type(NORM))
std = np.sqrt(NORM['obs_var']+NORM['epsilon'])
for nm in ['pot_pos','handle0_xpos','handle1_xpos','gripper0_to_handle0','gripper1_to_handle1','pot_quat','robot0_eef_pos','robot1_eef_pos']:
    print(nm, 'std mm', np.round(std[P[nm]]*1000,2), ' 3mm in sd units', np.round(0.003/std[P[nm]],2), ' 10mm', np.round(0.01/std[P[nm]],2))
print('clip_obs', NORM['clip_obs'])
```