HYPOTHESIS: The target environment has two actuation changes: every action (arm and gripper) takes effect two control steps late, and the joint controller is about half as stiff (fitted kp about 22 with critical damping, against 48 in training), which makes the arm respond about 0.71x as fast; the policy's commands then act on a stale and slower arm, so the hand is misplaced when the gripper closes and the carton is knocked over or grasped late.

The one-step model fit is clear: the training data returns kp 48, kd 14.7 at delay 0 (the documented 50 and critical damping), while the target data is best fitted at a delay of exactly 2 steps with kp 21.7 and kd 9.65 (still critically damped), with five times lower error than delays 1 or 3. The gripper shows the same two-step shift but an unchanged finger speed, so the delay affects all eight action channels while the softer response affects only the arm. Next I want to understand how this makes the policy fail: I will summarise each target episode (did the carton get knocked over, how many grasp onsets, how much the commands chatter) against its matched training episode, and measure how much the saturated arm commands flip sign in the target. If failures are mostly tipped cartons or lost grasps accompanied by more sign-flipping (hunting) near the carton, the delay-induced overshoot is the mechanism; if the arm is simply slower but otherwise smooth, the softer controller is the main problem.

```python
MP = OBS_FIELDS['milk_pos']; MQ = OBS_FIELDS['milk_quat']
def tilt_deg(quat):
    # angle between carton z axis and world z from quaternion (x,y,z,w)
    x, y, z, w = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    zz = 1 - 2 * (x * x + y * y)
    return np.degrees(np.arccos(np.clip(zz, -1, 1)))

def grasp_onsets(ph):
    g = ph[:, 1].astype(int)
    return int(((g[1:] - g[:-1]) == 1).sum() + g[0])

print('ep | TRAIN succ, grasp onsets, t(tilt>30), final milk z | TARGET succ, grasp onsets, t(tilt>30), final tilt, final milk pos, phases reached')
for e in range(20):
    out = []
    for d in (tr, tg):
        o = d['obs'][e]; tl = tilt_deg(o[:, MQ])
        tt = np.argmax(tl > 30) if (tl > 30).any() else -1
        out.append((int(d['success'][e]), grasp_onsets(d['phases'][e]), tt, tl[-1], o[-1, MP]))
    reached = ''.join('X' if s >= 0 else '.' for s in tg['phase_first_step'][e])
    print(f'{e:2d} | {out[0][0]} {out[0][1]:2d} {out[0][2]:4d} {out[0][4][2]:.3f} | {out[1][0]} {out[1][1]:2d} {out[1][2]:4d} {out[1][3]:5.1f} {np.round(out[1][4],3)} {reached}')

# chatter: sign flips of saturated arm commands and of gripper command
def flips(act, T=slice(0, 250)):
    a = act[:, T]
    s = np.sign(a)
    return (s[:, 1:] != s[:, :-1]).sum(1).mean(0)
print('\nmean sign flips per episode, steps 0-250, per action dim')
print(' train(20):', np.round(flips(act_tr[:20]), 1))
print(' target   :', np.round(flips(act_tg), 1))
print('mean sign flips per episode, steps 0-80')
print(' train(20):', np.round(flips(act_tr[:20], slice(0, 80)), 1))
print(' target   :', np.round(flips(act_tg, slice(0, 80)), 1))

# pre-clip output magnitudes
W = {n: load_original(n) for n in NAMES}
def fwd(Wd, obs):
    x, pre0, h0, pre1, h1, out = policy_forward(Wd, obs)
    return x, pre0, h0, pre1, h1, out
x, pre0, h0, pre1, h1, out = fwd(W, obs_tr[:20].reshape(-1, 64))
print('\npre-clip |out| percentiles (train):', np.round(np.percentile(np.abs(out), [10, 50, 90], axis=0), 2))
xg, pre0g, h0g, pre1g, h1g, outg = fwd(W, obs_tg.reshape(-1, 64))
print('pre-clip |out| percentiles (target):', np.round(np.percentile(np.abs(outg), [10, 50, 90], axis=0), 2))
print('check forward == recorded actions (target): max diff', np.abs(np.clip(outg, -1, 1) - act_tg.reshape(-1, 8)).max())
print('normalised input |x| max per field (target vs train):')
for k, s in OBS_FIELDS.items():
    print(f'  {k:18s} train p99 {np.percentile(np.abs(x[:, s]), 99):6.2f} max {np.abs(x[:, s]).max():6.2f} | target p99 {np.percentile(np.abs(xg[:, s]), 99):6.2f} max {np.abs(xg[:, s]).max():6.2f}')
print('clip_obs', NORM['clip_obs'] if isinstance(NORM, dict) else NORM)
```