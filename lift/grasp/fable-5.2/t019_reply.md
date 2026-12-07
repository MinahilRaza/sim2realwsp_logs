HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy's reach is a slanted dive that (i) arrives with a lateral error still uncorrected (finger lands on the cube when g2c y is about 15 mm, as in target episodes 6, 16, 18) and (ii) overshoots in x before the fingers close (cube pinched behind the grip site), and it holds with soft feedback; the light cube forgives all three, the heavy cube jams, pivots out or sags.

The last run shows that the three target episodes that jammed or stalled (6, 16, 18) all arrived at cube-top height with g2c y = +14 to +15 mm, where the open finger (40 mm from the centre) overlaps the cube footprint (half-extent 25-29 mm). Over the 100 training episodes the lateral error at that moment is biased (mean +5.9 mm, spread 6.6 mm, up to 18 mm) and the estimated finger clearance is negative in 19 of them, so this is a general property of the approach, not of a few episodes. In x the gripper arrives 11 mm short and is still travelling at 1.1 mm per step, ending 8 mm past the centre at lift-off; only offsets beyond -16 mm drop in training (9 of 28) whereas the target already drops in the -12 to -16 mm band (3 of 8). Next I want to know why the lateral error is not removed in time: whether the lateral joints (0 and 2) are saturated during the approach, in which case the arm is rate limited, or whether they are commanded weakly while several centimetres of error remain, in which case the lateral response is simply too soft and can be strengthened. I will tabulate a0 and a2 against g2c y through the approach and the relation between initial and arrival lateral error.

```python
# lateral servo during approach: actions on joints 0 and 2 vs remaining lateral error
print('ep 6 (train) approach: step, g2c y, eef y velocity (mm/step), a0, a2, joint vel 0, 2')
e = 6
for s in range(0, 90, 6):
    o = To[e, s]
    print(f' {s:3d} gy {o[8]*1000:+6.1f} mm  gx {o[7]*1000:+6.1f}  gz {o[9]*1000:+6.1f} | vy {(To[e,s+1,46]-o[46])*1000:+.2f} | a0 {Ta[e,s,0]:+.2f} a2 {Ta[e,s,2]:+.2f} a4 {Ta[e,s,4]:+.2f} a6 {Ta[e,s,6]:+.2f} | a1 {Ta[e,s,1]:+.2f} a3 {Ta[e,s,3]:+.2f} a5 {Ta[e,s,5]:+.2f}')

# across training episodes: initial lateral error vs error at fingertip arrival
g0 = To[:, 0, 8]; ga = pT.gy.values
print('\ncorr(initial gy, arrival gy) = %.3f ; regression arrival = %.3f * initial + %.4f' % (np.corrcoef(g0, ga)[0, 1], *np.polyfit(g0, ga, 1)))
print('initial gy: mean %.4f std %.4f min %.4f max %.4f' % (g0.mean(), g0.std(), g0.min(), g0.max()))
gx0 = To[:, 0, 7]
print('corr(initial gx, arrival gx) = %.3f ; arrival gx = %.3f * initial gx + %.4f' % (np.corrcoef(gx0, pT.gx.values)[0, 1], *np.polyfit(gx0, pT.gx.values, 1)))
print('corr(initial gx, lift-off gx first attempt):')
first = aT.groupby('ep').first()
print('   %.3f (n=%d); corr(arrival gx, lift-off gx) = %.3f' % (np.corrcoef(gx0[first.index], first.gx)[0, 1], len(first), np.corrcoef(pT.gx.values[first.index], first.gx)[0, 1]))
print('   corr(cube x, lift-off gx) = %.3f ; corr(cube y, lift-off gx) = %.3f; corr(initial gy, lift-off gx) = %.3f' % (np.corrcoef(To[first.index, 0, 0], first.gx)[0, 1], np.corrcoef(To[first.index, 0, 1], first.gx)[0, 1], np.corrcoef(g0[first.index], first.gx)[0, 1]))

# how hard do the lateral joints work? distribution of |a0|, |a2| in approach (steps 10-70) binned by |gy|
appr = np.zeros(To.shape[:2], dtype=bool); appr[:, 10:70] = True
gyabs = np.abs(To[..., 8])
print('\nTRAIN approach (steps 10-70): lateral action vs remaining lateral error (signed toward the cube)')
sgn = np.sign(To[..., 8])
for lo, hi in [(0, 0.003), (0.003, 0.006), (0.006, 0.01), (0.01, 0.015), (0.015, 0.02), (0.02, 0.03), (0.03, 0.05)]:
    m = appr & (gyabs >= lo) & (gyabs < hi)
    if m.sum() < 10: continue
    vy = np.zeros_like(gyabs); vy[:, :-1] = To[:, 1:, 46] - To[:, :-1, 46]
    print(f' |gy| in [{lo*1000:4.0f},{hi*1000:4.0f}) mm n={m.sum():5d}: mean a0*sign {np.mean(Ta[..., 0][m]*sgn[m]):+.3f}  a2*sign {np.mean(Ta[..., 2][m]*sgn[m]):+.3f}  frac |a0|>0.99 {np.mean(np.abs(Ta[..., 0][m])>0.99):.2f}  frac |a2|>0.99 {np.mean(np.abs(Ta[..., 2][m])>0.99):.2f} | closing speed toward cube {np.mean(vy[m]*sgn[m])*1000:+.3f} mm/step')
```