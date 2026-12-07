HYPOTHESIS: The 2-step action delay leaves the policy's derivative inputs (joint_acc, joint_vel, gripper_qvel), through which it reads the effect of its own last action, 2 steps staler, so its fast self-feedback loop oscillates at period 6 instead of dithering at period 2. The resulting slow swings of the joint and gripper commands leave the hand and fingers in the wrong place and configuration near the carton (fingers half-closed above the carton top), which topples the carton or spoils the grasp.

The gripper data partly qualify the story. Partial closing near the carton is normal in training too: the median minimum opening is 50 mm. But in the target the fingers reverse direction 12-76 times before the grasp, against 1-11 in training. The minimum opening is often 2-28 mm, and every topple happens with the hand near the carton top (eef z 0.92-0.96 m, carton top at 0.96 m) and the fingers at 35-45 mm, narrower than the 5 cm carton. So the oscillation in the command loops is the root cause, and it shows up in both the gripper and the arm. To design a fix I need to know which inputs carry the self-feedback and how strong it is. I'll compute finite-difference Jacobians of the pre-clip outputs with respect to the normalised joint_acc, joint_vel and gripper_qvel inputs on training states. I'll also fit how joint_acc and gripper_qvel respond to the commands at each lag in both environments (a model of the plant). If the diagonal da_j/dacc_j is large and negative (relative to how acc responds to a_j), that confirms a destabilising self-feedback through joint_acc. The same reading for joint_vel would implicate that pathway too.

```python
rng = np.random.default_rng(0)
samp = obs_tr[:40, 10:480].reshape(-1,64); samp = samp[rng.choice(len(samp), 4000, replace=False)]
xs = normalize(samp)
sd = np.sqrt(NORM['obs_var'] + NORM['epsilon'])
def fwd_x(W, x):
    h0 = np.tanh(x @ W['W0'].T + W['b0']); h1 = np.tanh(h0 @ W['W1'].T + W['b1']); return h1 @ W['W2'].T + W['b2']
o0 = fwd_x(W, xs)
print('check fwd_x matches', np.abs(o0 - np.asarray(policy_forward(W, samp)[-1])).max())
def jac_group(gname, eps=0.05):
    sl = OBS_FIELDS[gname]; idx = range(sl.start, sl.stop); J = []
    for i in idx:
        xp = xs.copy(); xp[:, i] += eps; xm = xs.copy(); xm[:, i] -= eps
        J.append(((fwd_x(W, xp) - fwd_x(W, xm))/(2*eps)).mean(0))
    return np.array(J).T   # 8 x n
for gname in ['joint_acc','joint_vel','gripper_qvel','gripper_qpos','joint_pos']:
    J = jac_group(gname)
    print(gname, 'mean d(out)/d(x_norm), rows = action dims:\n', J.round(2))
print('std of acc, vel (raw):', sd[OBS_FIELDS['joint_acc']].round(2), sd[OBS_FIELDS['joint_vel']].round(3), sd[OBS_FIELDS['gripper_qvel']].round(4))
```