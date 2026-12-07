HYPOTHESIS: the target gripper closes ~3x more slowly, and because the network's arm-motion decision (carry onset) is driven by the hand/carton configuration and not by the finger state, it carries off before the fingers close, dragging and toppling the carton.

The counterfactual shows that reporting the fingers as closed does not change the arm command (steps 80-96 are already a full "carry" command either way), i.e. the carry onset is triggered by the hand reaching the grasp pose, not by finger closure; conversely finger state does affect the gripper command (step 72: fingers "closed" while above the carton → open). So two fix families are plausible: (1) slow the arm (scale the arm output rows) so the sequence takes long enough for the slow fingers, or (2) make the carry-onset computation read the finger state (gate on gripper_qpos). To judge (1) I need the pre-clip output distribution (saturation would defeat a linear rescale) and the sensitivity of arm actions to the velocity inputs; for (2) I need to find the hidden units that switch at carry onset. I start with the output statistics.

```python
x, pre0, h0, pre1, h1, out = policy_forward(W, tr['obs'].reshape(-1,64))
out = out.reshape(100,500,8)
print('fraction of arm outputs saturated (|pre-clip|>1):', (np.abs(out[:,:,:7])>1).mean())
print('percentiles of |pre-clip arm output|:', np.percentile(np.abs(out[:,:,:7]), [50,75,90,95,99]))
for j in range(8):
    print(j, 'pct |pre-clip|', np.percentile(np.abs(out[:,:,j]), [50,90,99]).round(2))
# effective speed if W2 arm rows scaled by s: mean |clip(s*out)| / mean |clip(out)|
a_orig = np.clip(out[:,:,:7],-1,1)
for s in [0.5, 0.33, 0.25, 0.2, 0.15, 0.1]:
    a_s = np.clip(s*out[:,:,:7],-1,1)
    print(f's={s}: mean|a_s|/mean|a| = {np.abs(a_s).mean()/np.abs(a_orig).mean():.3f}; sign agreement {(np.sign(a_s)==np.sign(a_orig)).mean():.3f}')
# dependence on joint_vel/joint_acc inputs: scale them by 1/3 in obs and see action change
obs_f = tr['obs'].reshape(-1,64).copy()
obs_v = obs_f.copy(); obs_v[:, 35:49] *= 1/3
a0 = policy_act(W, obs_f); a1 = policy_act(W, obs_v)
print('mean |da| when joint_vel/acc scaled by 1/3:', np.abs(a1-a0).mean(axis=0))
obs_v2 = obs_f.copy(); obs_v2[:, 35:49] = 0
a2 = policy_act(W, obs_v2)
print('mean |da| when joint_vel/acc zeroed:', np.abs(a2-a0).mean(axis=0))
```