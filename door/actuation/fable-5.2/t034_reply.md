HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50; handle progress is driven by joint 1, which is saturated and therefore 30% slower than in training, while joint 2 is pushed back about as fast as in training because its unsaturated, oscillating command delivers less than its reaction load, so handle progress per unit of joint-1 advance falls below about 0.175 m/rad, the posture schedule runs out near 1.09 rad, and the handle locks.

The per-joint breakdown refines the mechanism and changes the edit. Over the turn, joint 1 is the productive joint (projection 0.21-0.26 m/rad, 18-22 mm/s of tangent speed in target against 33-36 in training); joint 2 being pushed back subtracts 6-8 mm/s in target and 9-10 in training; and joint 5 also subtracts 3.5-4.5 mm/s because its motion runs against the handle tangent. So the efficiency loss comes from the productive joint being slower while the counterproductive motions stay about the same size. Two consequences follow. First, scaling row 5 is wrong: joint 5 is essentially unloaded, so more command just makes it faster (its subtraction grows from 3.5 to 4.8 mm/s in episode 5) and pushes it further ahead of joint 1, so row 5 should stay unscaled. Second, joint 2 is the largest lever: its load is 1.09 in command units, above capacity, and each 0.1 of mean command is worth about 2.4 mm/s, but the scaled command only rises from 0.78 to 0.83 because its swings get clipped. I need to know which inputs make a2 swing, so I will measure, channel by channel, how much of the fast variation of a0, a2 and a3 in the recorded target turn phase disappears when that single input is smoothed.

```python
n = 20
O = tg['obs'][:n]; m = turn_mask(tg, n)
def hp_std_actions(Wd, Oin):
    a = policy_forward(Wd, Oin.reshape(-1, 64))[-1].reshape(n, 500, 8)
    hp = highpass(a.transpose(0, 2, 1).reshape(-1, 500)).reshape(n, 8, 500).transpose(0, 2, 1)
    return hp[m].std(0), np.clip(a, -1, 1)[m].mean(0)
base_hp, base_mean = hp_std_actions(W, O)
print('original: fast (high-pass) std of pre-clip a0,a2,a3:', base_hp[[0, 2, 3]].round(3), ' mean clipped a0,a2,a3:', base_mean[[0, 2, 3]].round(3))
names = {35 + j: f'vel_j{j}' for j in range(7)}; names.update({42 + j: f'acc_j{j}' for j in range(7)}); names.update({60: 'grip_pos0', 61: 'grip_pos1', 62: 'grip_vel0', 63: 'grip_vel1'})
res = []
for k, nm in names.items():
    O2 = O.copy(); O2[:, :, k] = smooth(O[:, :, k])
    hp, mean = hp_std_actions(W, O2)
    res.append((nm, *(hp[[0, 2, 3]] - base_hp[[0, 2, 3]]), *(mean[[0, 2, 3]] - base_mean[[0, 2, 3]])))
df = pd.DataFrame(res, columns=['channel smoothed', 'd_std_a0', 'd_std_a2', 'd_std_a3', 'd_mean_a0', 'd_mean_a2', 'd_mean_a3'])
print(df.round(3).to_string(index=False))
# pre-clip a2 distribution in the turn: how much is slow trend vs fast swing, and clipped mean under scaling
a_all = policy_forward(W, O.reshape(-1, 64))[-1].reshape(n, 500, 8)
a2 = a_all[..., 2][m]; a2_slow = smooth(a_all[..., 2])[m]
print('\na2 pre-clip in target turn: mean %.2f, total std %.2f, slow-part std %.2f, fast-part std %.2f' % (a2.mean(), a2.std(), a2_slow.std(), (a2 - a2_slow).std()))
for s in (1.0, 1.539, 1.667, 2.5):
    print('  scale %.3f: mean clipped a2 = %.3f ; if fast part removed: %.3f' % (s, np.clip(s * a2, -1, 1).mean(), np.clip(s * a2_slow, -1, 1).mean()))
a2h = a_all[..., 2]; hbins = [(0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.05)]
hh = np.abs(O[..., 13])
print('mean pre-clip a2 by handle bin (target):', [round(float(a2h[(hh > lo) & (hh < hi) & (O[..., 6] < 0.1)].mean()), 2) for lo, hi in hbins])
a_tr = policy_forward(W, tr['obs'][:20].reshape(-1, 64))[-1].reshape(20, 500, 8); hht = np.abs(tr['obs'][:20, :, 13])
print('mean pre-clip a2 by handle bin (train): ', [round(float(a_tr[..., 2][(hht > lo) & (hht < hi) & (tr['obs'][:20, :, 6] < 0.1)].mean()), 2) for lo, hi in hbins])
```