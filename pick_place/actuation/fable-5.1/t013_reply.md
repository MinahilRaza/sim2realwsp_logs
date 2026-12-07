HYPOTHESIS: the target arm controller has a 2-step command dead time and about half the stiffness (ω≈5 vs 7 rad/s); the policy relies heavily on joint velocity/acceleration feedback tuned to an immediately responding arm, so in the target its high-gain velocity nulling produces slow limit cycles and a much slower approach, breaking the learned arm–gripper coordination.

NORM is a dict with the usual keys. Now I compute the signed mean Jacobian (finite differences on the normalised input, converted to physical units) of each joint action with respect to its own joint position, velocity and acceleration, and of the gripper command with respect to finger position and the relative carton position. This tells me the sign and size of the velocity feedback (damping vs anti-damping) and how the gripper decision depends on state.

```python
sig = np.sqrt(NORM['obs_var']+NORM['epsilon']); mu = NORM['obs_mean']
print('clip_obs', NORM['clip_obs'], 'eps', NORM['epsilon'])
print('sigma joint_vel', np.round(sig[35:42],3), 'sigma joint_acc', np.round(sig[42:49],2), 'sigma jp', np.round(sig[14:21],3))
print('sigma milk_to_eef', np.round(sig[0:3],3), 'sigma eef_pos', np.round(sig[49:52],3), 'sigma grip', np.round(sig[60:62],4))
Js = np.zeros((8,64))
for i in range(64):
    xp = x.copy(); xp[:,i]+=eps
    Js[:,i] = ((fwd_from_x(W,xp)-base)/eps).mean(0)
print('signed dA_j/dq_j (per rad):', np.round([Js[j,14+j]/sig[14+j] for j in range(7)],2))
print('signed dA_j/dv_j (per rad/s):', np.round([Js[j,35+j]/sig[35+j] for j in range(7)],2))
print('signed dA_j/dacc_j (per rad/s^2):', np.round([Js[j,42+j]/sig[42+j] for j in range(7)],3))
print('full signed dA/dv matrix (normalised units):'); print(np.round(Js[:7,35:42],2))
print('full signed dA/dacc matrix (normalised units):'); print(np.round(Js[:7,42:49],2))
print('gripper a7 signed sens: milk_to_eef', np.round(Js[7,0:3],2), 'grip qpos', np.round(Js[7,60:62],2), 'grip qvel', np.round(Js[7,62:64],2), 'eef_pos', np.round(Js[7,49:52],2))
# Also: unsaturated-states-only Jacobian for joint vel (states where |out_j|<1)
```