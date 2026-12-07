HYPOTHESIS: The target environment makes the arm about 0.71x as fast (the joint controller behaves like the training one slowed in time by 0.71) and delays every action by two control steps; the policy's decisions depend on the joint speed it reads, so the slower arm produces premature gripper closing and sustained finger oscillation during the approach, which knocks the carton over or gives a bad grasp in most failed episodes; the dead time adds small oscillations but is not the main cause.

The comparison separates the candidates clearly. The velocity reading (A1 at 0.71) removes the gripper shift at corresponding start states (+0.44 to +0.06), brings the arm outputs closer to training (0.334 to 0.211), cuts close commands in the target approach from 30.5% to 12.9%, keeps open commands while holding at 2.9% and moves the release by one step; 0.65 and 0.78 give similar numbers, so it is not a tuned threshold. The gripper bias (A2) can also suppress closing in the approach but leaves the arm mismatch untouched and raises open commands while holding to 6.7% or 23.7% with a release 3-5.5 steps early, so it trades one failure for another. The anticipation edit (A3) and the larger arm gain (A4) leave the premature closing in place (shift +0.45 and +0.44) and A4 pushes the arm outputs further from training. Before saving A1, one risk remains to quantify: it raises the gain with which the arm commands respond to velocity by 1.41, and with the dead time that could strengthen the arm's oscillation. I will measure, on the recorded target states, how much larger the edited network's step-to-step command swings are than the original's per joint, how often its arm commands differ in sign, and how the edited command behaves in the ten steps before each successful recorded grasp, to check it still commits to closing there.

```python
oX_tg = outs_of(WX, obs_tg)
def hf_std_cmd(out, T=slice(10, 250)):
    o = np.clip(out, -1, 1); sm = smooth(o, 5)
    return (o - sm)[:, T].std((0, 1))
print('high-frequency std of clipped commands on recorded target states (steps 10-250), per action dim')
print('  original:', np.round(hf_std_cmd(base_out), 3)); print('  edited  :', np.round(hf_std_cmd(oX_tg), 3))
print('  training policy on training states:', np.round(hf_std_cmd(bt_all[:20]), 3))
print('mean |pre-clip output| original vs edited (target states, steps 10-250):', np.round(np.abs(base_out[:, 10:250]).mean((0, 1)), 2), np.round(np.abs(oX_tg[:, 10:250]).mean((0, 1)), 2))
print('sign agreement of arm commands edited vs original on target states (steps 10-250):', np.round((np.sign(oX_tg[:, 10:250, :7]) == np.sign(base_out[:, 10:250, :7])).mean((0, 1)), 3))
print('share of saturated arm commands (steps 10-150): original', np.round((np.abs(base_out[:, 10:150, :7]) >= 1).mean((0, 1)), 2), ' edited', np.round((np.abs(oX_tg[:, 10:150, :7]) >= 1).mean((0, 1)), 2))

# local response of each arm command to its own joint velocity (finite difference of 0.02 rad/s), original vs edited, on target approach states
def self_gain(Wd, Sset, dv=0.02):
    g = np.zeros(7)
    for j in range(7):
        op = Sset.copy(); om_ = Sset.copy(); op[:, 35 + j] += dv; om_[:, 35 + j] -= dv
        d = (policy_forward(Wd, op)[5][:, j] - policy_forward(Wd, om_)[5][:, j]) / (2 * dv)
        g[j] = np.median(d)
    return g
print('median d(command_j)/d(velocity_j) per rad/s on target approach states: original', np.round(self_gain(W, S_tg), 1), ' edited', np.round(self_gain(WX, S_tg), 1))
print('   plant gain: 0.162 rad/s per unit command in training, 0.114 in target -> loop gain (command per command):')
print('   training original', np.round(self_gain(W, S_tr) * 0.162, 2), '| target original', np.round(self_gain(W, S_tg) * 0.114, 2), '| target edited', np.round(self_gain(WX, S_tg) * 0.114, 2))

# pre-grasp commitment in successful recorded target grasps
print('\nten steps before the first grasp in target episodes that later lifted: close-command share and median a7')
ok = [e for e in range(20) if tg['phase_first_step'][e, 2] >= 0]
pre = np.concatenate([np.arange(tg['phase_first_step'][e, 1] - 10, tg['phase_first_step'][e, 1]) + 500 * e for e in ok])
flat_b = base_out.reshape(-1, 8); flat_x = oX_tg.reshape(-1, 8)
print(f'  original: share {(flat_b[pre, 7] > 0).mean():.2f} median {np.median(flat_b[pre, 7]):+.2f} | edited: share {(flat_x[pre, 7] > 0).mean():.2f} median {np.median(flat_x[pre, 7]):+.2f}')
pre4 = np.concatenate([np.arange(tg['phase_first_step'][e, 1] - 4, tg['phase_first_step'][e, 1] + 1) + 500 * e for e in ok])
print(f'  last 5 steps: original share {(flat_b[pre4, 7] > 0).mean():.2f} | edited share {(flat_x[pre4, 7] > 0).mean():.2f}')
for e in ok:
    g = tg['phase_first_step'][e, 1]
    print(f'   ep {e:2d} grasp {g}: recorded a7 {np.round(base_out[e, g-8:g+1, 7], 1)}  edited {np.round(oX_tg[e, g-8:g+1, 7], 1)}')
```