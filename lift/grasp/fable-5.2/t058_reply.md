HYPOTHESIS: the cube is about three times heavier in the target environment; it does not centre between the closing fingers, so in the closed hand it sits about 10 mm off the grip point in y (with the fingers correspondingly asymmetric), and the policy reads this as a sideways reach error whose joint-1 component presses the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy.

The unit-level localisation shows the joint-1 response to the y offset is spread over many first-layer units (the top 20 carry only 60%, with contributions of both signs). So there is no small set of units to edit; the pathway is best described as one input column feeding a distributed computation. That suggests acting on what the column reads rather than on units. In a closed hand the cube's offset from the grip point is just minus the offset of the finger midpoint (episode 6: fingers 15.0 and 33.9 mm, midpoint -9.5 mm, cube offset +10.2 mm). The physically meaningful sideways error for a parallel gripper is the cube's offset from the midpoint between the fingers, which is the same as the current reading whenever the fingers are open and symmetric. I will check this relation on the data (slope and sign in closed-hand states, and that the midpoint is zero throughout the approach). Then I will evaluate a second candidate (G1) in memory: let every first-layer unit read "y offset plus finger midpoint" by adding the y-offset column, suitably scaled, to the two finger-position columns. Predictions: approach actions exactly unchanged, normal holds nearly unchanged, and the stall and jam drives raised by about the amount the "offset set to zero" counterfactual gave (+0.10 to +0.17).

```python
sd = np.sqrt(NORM['obs_var'] + NORM['epsilon']); mu = NORM['obs_mean']
mid = lambda O: (O[..., 56] + O[..., 57]) / 2          # finger midpoint offset (m), in finger coordinates
# 1) relation between g2c y and finger midpoint in closed-hand states with the cube between the fingers
for nm, H in (('train holds', hold_all_tr), ('target holds', hold_all_tg), ('ep6 stall', grp['ep6 stall']), ('ep16 jam', grp['ep16 jam']), ('ep18 jam', grp['ep18 jam'])):
    gy = H[:, 8] * 1000; m_ = mid(H) * 1000
    sl = np.polyfit(m_, gy, 1) if m_.std() > 0.3 else (np.nan, np.nan)
    print(f'{nm:13s}: gy mean {gy.mean():+6.2f} sd {gy.std():5.2f} | midpoint mean {m_.mean():+6.2f} sd {m_.std():5.2f} | gy + midpoint: mean {np.mean(gy + m_):+6.2f} sd {np.std(gy + m_):5.2f} | slope gy~mid {sl[0]:+.2f}')
# 2) finger symmetry when not in contact: approach and free closing
app_all = To[:, 5:76].reshape(-1, 60)
print('approach (t=5..75, all train eps): |midpoint| mean %.4f mm, max %.4f mm' % (np.abs(mid(app_all)).mean() * 1000, np.abs(mid(app_all)).max() * 1000))
allT = To.reshape(-1, 60); far = allT[allT[:, 9] < -0.045]     # gripper >45 mm above the cube: no contact possible
print('all train states with gripper >45 mm above cube: n=%d, |midpoint| mean %.4f mm, 99th pct %.4f, max %.4f' % (len(far), np.abs(mid(far)).mean() * 1000, np.percentile(np.abs(mid(far)), 99) * 1000, np.abs(mid(far)).max() * 1000))

def make_G1(Wb, alpha=0.5):
    """first-layer units read (g2c_y + 2*alpha*finger_midpoint) instead of g2c_y."""
    Wn = {k: v.copy() for k, v in Wb.items()}
    c8 = Wb['W0'][:, 8]
    Wn['W0'][:, 56] = Wb['W0'][:, 56] + alpha * c8 * sd[56] / sd[8]
    Wn['W0'][:, 57] = Wb['W0'][:, 57] + alpha * c8 * sd[57] / sd[8]
    Wn['b0'] = Wb['b0'] + alpha * c8 * (mu[56] + mu[57]) / sd[8]
    return Wn
WG1 = make_G1(W)
# sanity: G1 on a state equals the original policy on the same state with g2c y replaced by gy + midpoint
Otest = grp['ep6 stall'].copy(); Oeq = Otest.copy(); Oeq[:, 8] = Otest[:, 8] + mid(Otest)
print('sanity: max |G1(obs) - original(obs with gy+midpoint)| =', np.abs(policy_act(WG1, Otest) - policy_act(W, Oeq)).max())
print('normalised clip check: max |x8| over all data %.2f (clip %.0f)' % (np.abs(normalize(allO)[:, 8]).max(), NORM['clip_obs']))

print('\ngroup: drive base -> F1 -> G1 | a1 base -> G1 | a7 base -> G1 (flips) | mean |d arm a| under G1')
for gn, O in grp.items():
    v0, a0_ = drive_and_grip(W, O); v1, _ = drive_and_grip(WF1, O); v2, a2_ = drive_and_grip(WG1, O)
    print(f'  {gn:22s}: drive {v0.mean():+.3f} -> {v1.mean():+.3f} -> {v2.mean():+.3f} | a1 {a0_[:,1].mean():+.3f} -> {a2_[:,1].mean():+.3f} | a7 {a0_[:,7].mean():+.2f} -> {a2_[:,7].mean():+.2f} (flips {np.mean(np.sign(a0_[:,7])!=np.sign(a2_[:,7])):.3f}) | mean|d arm| {np.abs(a2_[:,:7]-a0_[:,:7]).mean():.4f} max {np.abs(a2_[:,:7]-a0_[:,:7]).max():.3f}')
```