HYPOTHESIS: the cube is about three times heavier in the target environment; it does not centre between the closing fingers, so the policy reads the off-centre cube in its closed hand as a sideways reach error and presses the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy on an out-of-range tilt reading.

The finger-midpoint reading (G1) does what the mechanism predicts. In closed-hand states the y offset plus the finger midpoint is zero to within about 2 mm, and the midpoint is zero (0.02 mm) throughout the approach. So approach actions are unchanged (mean change 0.0004) and normal holds barely move (drive +0.012 to +0.016 in training, +0.059 to +0.061 in the target). The stall drive rises from +0.052 to +0.183 and the episode 16 jam from -0.067 to +0.129, well above the 0.058 needed to carry the heavy cube. The episode 18 jam improves from -0.145 to -0.048 but stays negative. G1 is clearly better than the output-row projection F1 (stall +0.095, jams still negative). Next I need the consequences in closed loop as far as I can infer them:

- **Where the stall would settle under G1:** the drive-against-height curve for the episode 6 stall and for normal holds, under both loads, with and without a load feed-forward on joints 1, 3 and 5.
- **Where G1 changes the closing and first-lift phase in training:** which episodes and steps see large action changes, to judge the risk to grasps that currently work.

```python
SH2 = np.arange(-30, 46, 5)
def curve(Wx, O, ff=0.0):
    out = []
    for s in SH2:
        Os, _ = shift_states(O, s / 1000, iters=3)
        out.append(vdrive(Wx, Os)[0].mean() + ff)
    return np.array(out)
def stable_eq(v, load):
    eq = np.nan
    for k in range(len(SH2) - 1):
        if v[k] >= load and v[k + 1] < load:
            eq = SH2[k] + (v[k] - load) / (v[k] - v[k + 1]) * 5
    return eq
FF = 0.038      # vertical drive supplied by a feed-forward equal to the measured extra load (a1 -0.050, a3 +0.026, a5 +0.023)
stall = Go[6, 130:499:2][:150]            # 185 states; fine (random phase not an issue: includes both parities? use every step instead)
stall = Go[6, 130:430]
print('episode 6 stall (cube z %.1f mm): drive vs height shift' % ((stall[:, 2].mean() - 0.8) * 1000))
print('  shift mm   ', ' '.join(f'{s:+6d}' for s in SH2))
cb = curve(W, stall); cg = curve(WG1, stall)
print('  original   ', ' '.join(f'{x:+6.3f}' for x in cb))
print('  G1         ', ' '.join(f'{x:+6.3f}' for x in cg))
for nm, c in (('original', cb), ('G1', cg)):
    print(f'  {nm:9s}: stable equilibrium shift: target load {stable_eq(c, LOAD_TG):+5.1f} mm -> cube z {(stall[:,2].mean()-0.8)*1000 + stable_eq(c, LOAD_TG):5.1f} mm | with feed-forward {stable_eq(c + FF, LOAD_TG):+5.1f} -> {(stall[:,2].mean()-0.8)*1000 + stable_eq(c + FF, LOAD_TG):5.1f} mm')

for nm, O, load in (('train hold', sample(mtr, To, 400), LOAD_TR), ('target hold', sample(mtg, Go, 400), LOAD_TG)):
    cb = curve(W, O); cg = curve(WG1, O)
    print(f'{nm}: equilibrium shift original {stable_eq(cb, load):+5.2f} mm, G1 {stable_eq(cg, load):+5.2f} mm, G1 + feed-forward {stable_eq(cg + FF, load):+5.2f} mm, original + feed-forward {stable_eq(cb + FF, load):+5.2f} mm')

# where does G1 change the closing / first-lift phase in TRAINING?
aB = policy_act(W, To.reshape(-1, 60)).reshape(100, 500, 8); aG = policy_act(WG1, To.reshape(-1, 60)).reshape(100, 500, 8)
dA = np.abs(aG[..., :7] - aB[..., :7]).mean(-1)
print('\ntraining rollouts, mean |d arm action| under G1 by time window:', {f'{lo}-{hi}': round(float(dA[:, lo:hi].mean()), 4) for lo, hi in [(0, 76), (76, 85), (85, 95), (95, 105), (105, 120), (120, 200), (200, 500)]})
print('a7 sign flips by window:', {f'{lo}-{hi}': round(float(np.mean(np.sign(aG[:, lo:hi, 7]) != np.sign(aB[:, lo:hi, 7]))), 4) for lo, hi in [(0, 76), (76, 85), (85, 95), (95, 105), (105, 120), (120, 200), (200, 500)]})
big = np.argwhere(dA[:, 80:130] > 0.25)
eps_big = np.unique(big[:, 0])
print('episodes with any step in t=80-130 where mean |d arm a| > 0.25:', eps_big.tolist())
for i in eps_big[:12]:
    tsel = np.where(dA[i, 80:130] > 0.25)[0] + 80
    t0 = tsel[0]
    print(f'  train ep{i:3d}: steps {tsel[0]}..{tsel[-1]} (n={len(tsel)}), at t={t0}: gy {To[i,t0,8]*1000:+5.1f} mid {mid(To[i,t0])*1000:+5.1f} g2c z {To[i,t0,9]*1000:+5.1f} cube z {(To[i,t0,2]-0.8)*1000:4.1f} tilt {tilt_deg(To[i,t0]):4.1f} | a1 {aB[i,t0,1]:+.2f}->{aG[i,t0,1]:+.2f} a2 {aB[i,t0,2]:+.2f}->{aG[i,t0,2]:+.2f} | first lift t={first_true(Ts[i]>0)}, success {int(Ts[i,-1])}')
```