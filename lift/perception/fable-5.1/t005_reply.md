HYPOTHESIS: the target environment corrupts only the cube-position sensor: observed cube_pos (and hence gripper_to_cube_pos) = true position + a constant +1.0 cm bias in x + white Gaussian noise with std ≈ 3 mm per axis, while the physics and all other observations are unchanged.

Target cube_pos fluctuates frame to frame (std 2.9 mm per axis, lag-1 autocorrelation ≈ 0) while the cube rests on the table, and its mean is offset from the training value by +1.00 cm in x (per-episode means 0.0089–0.0107) and 0 in y, z; eef_pos remains clean and gripper_to_cube_pos is exactly cube_pos − eef_pos in both environments. To confirm that the corruption is in the sensor and not in the physics, I will use the recorded reward, which the environment computes from the TRUE distance: in training, 1 − tanh(10·‖g2c_obs‖) (plus 0 or 0.25 grasp term) divided by 2.25 should reproduce the reward exactly; in the target, the reward should instead match the distance computed after removing the bias, and residual noise should remain. If the reward is consistent with the observed distance in training but not in target, the sensor-corruption hypothesis is confirmed and the physical cube is where it was in training.

```python
def reach_from_obs(O, shift=np.zeros(3)):
    g = O[:,1:,7:10] - shift  # reward after step t uses obs t+1
    d = np.linalg.norm(g, axis=-1)
    return 1 - np.tanh(10*d)
for name, O, R in [('train', obs_tr[:20], rew_tr[:20]), ('target', obs_tg, rew_tg), ('target-debiased', obs_tg, rew_tg)]:
    shift = np.array([0.01,0,0]) if 'debiased' in name else np.zeros(3)
    reach = reach_from_obs(O, shift)
    r = R[:,:-1]
    mask = r < 0.999  # not lifted
    # implied grasp term
    grasp_impl = r*2.25 - reach
    print(name, 'implied grasp term (should be 0 or 0.25): quantiles', np.quantile(grasp_impl[mask], [0,0.05,0.25,0.5,0.75,0.95,1]).round(4))
    # fraction near 0 or 0.25 within tolerance 0.01
    close = np.minimum(np.abs(grasp_impl[mask]), np.abs(grasp_impl[mask]-0.25))
    print('   fraction within 0.005 of {0,0.25}:', (close<0.005).mean().round(3), ' median abs residual', np.median(close).round(4))
```