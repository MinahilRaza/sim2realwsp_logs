HYPOTHESIS: The target environment delays every action by two control steps (and the arm is about 0.71x as fast); the policy's fast feedback loops, which only dither in training, become large limit cycles with this dead time, and the worst one is the gripper loop: the fingers flap between about 0.018 and 0.038 m during the approach instead of staying open, so the hand often arrives at the carton with half-closed fingers and knocks it over or fails to grasp.

The grasp-approach traces show something I had not expected: in training the fingers stay fully open (0.0393-0.0398) until the hand is over the carton and then close once, but in the target the fingers first close below 0.030 at steps 12-46 in 18 of 20 episodes, when the carton is still 10-17 cm away, and keep opening and closing with a period of roughly 10 steps. In episodes 2 and 16 the hand reaches the carton top with the fingers partly closed and the carton is knocked over. I now need to localise what drives this gripper oscillation inside the network. I will run counterfactual forward passes on the recorded target observations during the approach: replace one input group at a time (finger velocity, finger position, joint velocity, joint acceleration, and so on) by a smoothed copy or by its training-approach value and measure how much the gripper command's sign-flipping and the arm commands' fluctuation drop. I also want to check how the finger responds to the command (only its sign or its magnitude), since that decides whether an output-gain change can help the gripper at all. If smoothing the finger-velocity or finger-position inputs removes the oscillation of the gripper command, that feedback path is the component to edit.

```python
GV = OBS_FIELDS['gripper_qvel']
# 1. gripper plant: does finger motion depend on sign(a7) or on its magnitude? (use training data, lag 0 and 1)
g = obs_tr[:, :, GQ.start]; dg = g[:, 1:] - g[:, :-1]
a7 = act_tr[:, :-1, 7]
free = (g[:, :-1] > 0.026) & (g[:, :-1] < 0.037) & (g[:, 1:] > 0.026) & (g[:, 1:] < 0.037)   # away from limits and from the carton
print('TRAIN finger step change vs previous+current command bins (free motion):')
a_prev = np.concatenate([a7[:, :1] * 0, a7[:, :-1]], 1)
for lo, hi in [(-1.01, -0.99), (-0.99, -0.5), (-0.5, -0.1), (-0.1, 0.1), (0.1, 0.5), (0.5, 0.99), (0.99, 1.01)]:
    m = free & (a7 > lo) & (a7 <= hi) & (np.sign(a_prev) == np.sign(a7))
    print(f'   a7 in ({lo:+.2f},{hi:+.2f}] same sign as previous: mean dfinger {dg[m].mean()*1000:+.3f} mm  n={m.sum()}')

# 2. counterfactual: which input group carries the gripper-command oscillation in the target approach?
def smooth(xarr, k=9):
    ker = np.ones(k) / k
    pad = k // 2
    xp = np.concatenate([np.repeat(xarr[:, :1], pad, 1), xarr, np.repeat(xarr[:, -1:], pad, 1)], 1)
    return np.stack([np.apply_along_axis(lambda z: np.convolve(z, ker, mode='valid'), 0, xp[e]) for e in range(xarr.shape[0])])

T0, T1 = 5, 60    # approach window (before any grasp in target)
def flips_of(out, dim):
    s = np.sign(out[:, T0:T1, dim]); return (s[:, 1:] != s[:, :-1]).sum(1).mean()
def hf(out, dims):
    o = np.clip(out, -1, 1)[:, :, dims]; sm = smooth(o)
    return (o - sm)[:, T0:T1].std()

base_out = policy_forward(W, obs_tg.reshape(-1, 64))[5].reshape(20, 500, 8)
base_tr = policy_forward(W, obs_tr[:20].reshape(-1, 64))[5].reshape(20, 500, 8)
print(f'\napproach window steps {T0}-{T1}: gripper cmd sign flips  train {flips_of(base_tr,7):.1f}  target {flips_of(base_out,7):.1f}')
print(f'   fraction of steps with a7>0: train {(base_tr[:,T0:T1,7]>0).mean():.2f}  target {(base_out[:,T0:T1,7]>0).mean():.2f}')
obs_sm = smooth(obs_tg)
print('counterfactual on TARGET obs: replace one input group by its 9-step moving average')
print(f'{"group":18s} a7 flips  frac(a7>0)  hf-std a7   hf-std arm(0-6)')
print(f'{"(none)":18s} {flips_of(base_out,7):7.1f} {(base_out[:,T0:T1,7]>0).mean():10.2f} {hf(base_out,[7]):9.3f} {hf(base_out,list(range(7))):9.3f}')
for k, s in OBS_FIELDS.items():
    o2 = obs_tg.copy(); o2[:, :, s] = obs_sm[:, :, s]
    out2 = policy_forward(W, o2.reshape(-1, 64))[5].reshape(20, 500, 8)
    print(f'{k:18s} {flips_of(out2,7):7.1f} {(out2[:,T0:T1,7]>0).mean():10.2f} {hf(out2,[7]):9.3f} {hf(out2,list(range(7))):9.3f}')
for name, groups in dict(grip_pos_and_vel=['gripper_qpos', 'gripper_qvel'], joint_vel_and_acc=['joint_vel', 'joint_acc'],
                         all_vel_acc=['joint_vel', 'joint_acc', 'gripper_qvel']).items():
    o2 = obs_tg.copy()
    for k in groups: o2[:, :, OBS_FIELDS[k]] = obs_sm[:, :, OBS_FIELDS[k]]
    out2 = policy_forward(W, o2.reshape(-1, 64))[5].reshape(20, 500, 8)
    print(f'{name:18s} {flips_of(out2,7):7.1f} {(out2[:,T0:T1,7]>0).mean():10.2f} {hf(out2,[7]):9.3f} {hf(out2,list(range(7))):9.3f}')
```