HYPOTHESIS: Robot0's joint controller has about half its damping in the target environment (kd 7.65 instead of 14.8, same stiffness, robot1 unchanged), so robot0 runs up to 1.8 times faster and coasts 1.8 times further than the policy expects, and its overshoot and oscillation displace the pot or break one of the two grasps.

The last run shows three things that shape the fix. First, the policy already contains its own velocity feedback on robot0: the mean sensitivity of each joint command to its own joint velocity is -3.9, -0.1, -1.6, -4.2, -3.9, -2.2, -1.6 action units per rad/s (negative in 93-100% of states except joint 1), comparable in size to the damping the controller lost (about 2.9). Second, robot0's commands are often beyond the clip limit (joint 1 sits near 3 during the reach, about 30-50% of hold steps on joints 0, 2, 3 exceed 1), so a row rescale would mostly change static holding force rather than speed, whereas a velocity term vanishes at rest. Third, target joint speeds reach 0.25-0.30 rad/s against 0.11-0.17 in training. Before designing candidates I want to pin down where the target failures start and rule out a second change in the environment. I will trace pot displacement and yaw over the first 80 steps in target against the matched training episodes, compare robot1's and robot0's commands in the hold phase of successful episodes (a different pot weight would show as a different holding command), check robot0's gripper response, and compute how much each hidden unit contributes to the next layer, to see whether any units are constant and free to carry an added damping signal. If the pot is disturbed early by robot0 in failures and the holding commands match, the damping change alone explains the failures.

```python
def yaw_from_quat(qt):
    x, y, z, w = qt[..., 0], qt[..., 1], qt[..., 2], qt[..., 3]
    return np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

pot_t = tg['obs'][:, :, 0:3]; pot_r = Ro[:, :, 0:3]
yaw_t = yaw_from_quat(tg['obs'][:, :, 3:7]); yaw_r = yaw_from_quat(Ro[:, :, 3:7])
d0_t = np.linalg.norm(tg['obs'][:, :, 13:16], axis=-1); d0_r = np.linalg.norm(Ro[:, :, 13:16], axis=-1)
d1_t = np.linalg.norm(tg['obs'][:, :, 16:19], axis=-1); d1_r = np.linalg.norm(Ro[:, :, 16:19], axis=-1)
print('seed res | pot xy displacement (cm) at steps 15,20,25,30,40,60 target / train | |yaw change| deg at 30,60 target / train | min dist grip0-handle0 (cm) by step 40 tg/tr, at step')
for i in range(20):
    dxy_t = np.linalg.norm(pot_t[i, :, :2] - pot_t[i, 0, :2], axis=-1) * 100
    dxy_r = np.linalg.norm(pot_r[i, :, :2] - pot_r[i, 0, :2], axis=-1) * 100
    dy_t = np.abs(yaw_t[i] - yaw_t[i, 0]); dy_r = np.abs(yaw_r[i] - yaw_r[i, 0])
    st = [15, 20, 25, 30, 40, 60]
    print('%2d %s | %s / %s | %s / %s | %.1f@%d / %.1f@%d' % (seeds_t[i], 'S' if succ_t[i] else 'F',
          np.round(dxy_t[st], 1), np.round(dxy_r[st], 1), np.round(dy_t[[30, 60]], 0), np.round(dy_r[[30, 60]], 0),
          d0_t[i, :40].min() * 100, d0_t[i, :40].argmin(), d0_r[i, :40].min() * 100, d0_r[i, :40].argmin()))

# hold-phase commands in successful episodes (steps 250-500 while success holds)
ms_r = tr['is_success'][:, 250:].astype(bool) & tr['success'].astype(bool)[:, None]
ms_t = tg['is_success'][:, 250:].astype(bool) & succ_t[:, None]
print('hold-phase mean executed action, train succ :', tr['actions'][:, 250:][ms_r].mean(0))
print('hold-phase mean executed action, target succ:', tg['actions'][:, 250:][ms_t].mean(0))
print('hold-phase pot height above start, train %.3f target %.3f' % ((tr['obs'][:, 250:, 2] - 0.87)[ms_r].mean(), (tg['obs'][:, 250:, 2] - 0.87)[ms_t].mean()))

# gripper response in free motion: finger qpos change vs gripper action, first 12 steps
for robot, (gs, ai) in enumerate([(65, 7), (115, 15)]):
    for nm, d in [('train', tr), ('target', tg)]:
        dq_ = (d['obs'][:, 1:13, gs] - d['obs'][:, 0:12, gs]).ravel(); a_ = d['actions'][:, 0:12, ai].ravel(); v_ = d['obs'][:, 0:12, gs + 2].ravel()
        cf = np.linalg.lstsq(np.stack([v_, a_, np.ones_like(a_)], 1), dq_, rcond=None)[0]
        print('gripper%d %s: d finger = %.4f*qvel + %.5f*a + %.5f' % (robot, nm, *cf))

# unit contribution statistics on training states (candidates for carrying an added signal)
h0s = h0_tr.std(0); h1s = h1_tr.std(0)
imp0 = np.linalg.norm(W['W1'], axis=0) * h0s      # variable contribution of h0 units into layer 1
imp1 = np.linalg.norm(W['W2'], axis=0) * h1s      # variable contribution of h1 units into outputs
print('h0: std percentiles', np.percentile(h0s, [0, 1, 5, 25, 50]), ' importance percentiles', np.percentile(imp0, [0, 1, 5, 25, 50, 100]))
print('h1: std percentiles', np.percentile(h1s, [0, 1, 5, 25, 50]), ' importance percentiles', np.percentile(imp1, [0, 1, 5, 25, 50, 100]))
o0 = np.argsort(imp0)[:12]; o1 = np.argsort(imp1)[:12]
print('least important h0 units:', o0, ' imp', imp0[o0], ' std', h0s[o0], ' |mean|', np.abs(h0_tr.mean(0))[o0])
print('least important h1 units:', o1, ' imp', imp1[o1], ' std', h1s[o1], ' |mean|', np.abs(h1_tr.mean(0))[o1])
print('frac h0 saturated |h|>0.99: train %.3f target %.3f ; h1: train %.3f target %.3f' % ((np.abs(h0_tr) > .99).mean(), (np.abs(h0_tg) > .99).mean(), (np.abs(h1_tr) > .99).mean(), (np.abs(h1_tg) > .99).mean()))
```