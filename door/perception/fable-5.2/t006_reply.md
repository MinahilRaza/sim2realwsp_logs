HYPOTHESIS: The target environment's handle_pos sensor reads +1.0 cm too far along world x (constant in every episode and at every step) and adds white Gaussian noise of 3 mm std per axis; both errors pass unchanged into handle_to_eef_pos, so the policy aims 1 cm away from the real handle and fails to engage it in about a third of episodes.

Run 5 pins the sensor error down precisely: the per-episode mean error is (0.0100, 0.0000, 0.0000) m in the world frame with only 0.1 mm spread across episodes, it does not change across the episode, and the remaining error is white (lag-1 autocorrelation about 0.00) and Gaussian (excess kurtosis about 0.06) with std 3.0 mm on each axis. Expressed in the door frame the bias varies more between episodes (0.7 mm), so it is a world-frame offset rather than a handle moved on the door leaf. Before I rely on this I need two independent checks. First, the reward is computed from the true gripper-to-handle distance, so I can test whether the recorded rewards match my model's handle position or the observed one; that tells me whether the handle is physically where training geometry says. Second, I will check whether anything else changed: noise in other fields via second differences, and arm dynamics via a comparison of how joints respond to actions in both data sets.

```python
# A) reward consistency: r = 0.25*(1-tanh(10 d)) + min(0.25, 0.25*|hq|/(pi/2)) unless hinge>0.3 -> 1; reward computed AFTER step
def reward_from(d, hq_next, hinge_next):
    r = 0.25 * (1 - np.tanh(10 * d)) + np.minimum(0.25, 0.25 * np.abs(hq_next) / (np.pi / 2))
    return np.where(hinge_next > 0.3, 1.0, r)
def check(O, R, handle_true, tag):
    ee = fld(O, 'eef_pos').astype(np.float64)
    hq = fld(O, 'handle_qpos')[..., 0]; hg = fld(O, 'hinge_qpos')[..., 0]
    d_obs = np.linalg.norm(fld(O, 'handle_to_eef_pos'), axis=-1)
    d_true = np.linalg.norm(handle_true - ee, axis=-1)
    # reward at step t corresponds to state at t+1
    r_obs = reward_from(d_obs[:, 1:], hq[:, 1:], hg[:, 1:]); r_true = reward_from(d_true[:, 1:], hq[:, 1:], hg[:, 1:])
    Rr = R[:, :-1]
    print(f'{tag}: rms(reward - r_from_observed_handle) = {np.sqrt(np.mean((Rr - r_obs) ** 2)):.5f}   rms(reward - r_from_model_handle) = {np.sqrt(np.mean((Rr - r_true) ** 2)):.5f}')
check(O_tr, tr['rewards'], pred_tr, 'train ')
check(O_tg, tg['rewards'], pred_tg, 'target')

# B) noise in other fields: rms of second time-difference, train(first 20) vs target
print('\nrms second difference per field (train[:20] vs target):')
for name, sl in F.items():
    a = np.diff(O_tr[:20, :, sl], n=2, axis=1); b = np.diff(O_tg[:, :, sl], n=2, axis=1)
    print(f'  {name:20s} train {np.sqrt((a ** 2).mean()):.5f}  target {np.sqrt((b ** 2).mean()):.5f}')

# consistency checks on redundant fields in target
jp = fld(O_tg, 'joint_pos')
print('\ntarget max |cos(joint_pos) - joint_pos_cos|', np.abs(np.cos(jp) - fld(O_tg, 'joint_pos_cos')).max(), ' sin:', np.abs(np.sin(jp) - fld(O_tg, 'joint_pos_sin')).max())
```