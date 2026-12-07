HYPOTHESIS: the cube is about three times heavier in the target environment; it is clamped off-centre between asymmetric fingers (a configuration absent from training), and the policy's extrapolated responses to both the off-centre cube reading and the asymmetric finger readings press the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy on an out-of-range tilt reading.

The routing check is clean: sending the feed-forward through unit 191, through both units, or as a plain bias gives the same closed-hand drives to within 0.003, and only the plain bias leaks into the approach, so the gated version stays.

The per-episode view exposes a problem I had not seen in the group averages. In target episode 1, the hold where the cube tilts up to 17° in the fingers, the fraction of steps with a positive (closing) gripper command falls from 0.84 to 0.54 under the saved edit. The gripper integrates the sign of that command, so a fraction near one half could let the grip wander open on exactly the kind of hold that is already slipping. The likely cause is the tilt removal: the tilt reading appears to make the policy squeeze harder when the cube tilts in the hand, which is a useful function at moderate tilt even though the same reading freezes the policy at 90°.

Smaller effects are that episodes 3, 0 and 8, whose finger midpoint is positive, lose an upward push they were getting by accident (episode 3's hold is predicted about 4 mm lower, still above 60 mm).

I need to see this precisely before deciding. I will compute the gripper command (mean and fraction positive) in hold states binned by tilt angle, for the original policy, each edit component alone, and the tilt reading scaled by 0.5 and 0.25, and I will run the gripper integrator on the resulting sign sequences for episode 1 to see how far the grip command would sag.

```python
def variant_weights():
    return {'original': W, 'G1+S1 only': build2(W, tilt_scale=1.0, m=0.0), 'F2 only': build2(W, alpha=0.0, sym=0.0, tilt_scale=1.0, m=1.0),
            'tilt x0 only': build2(W, alpha=0.0, sym=0.0, tilt_scale=0.0, m=0.0), 'tilt x0.25 only': build2(W, alpha=0.0, sym=0.0, tilt_scale=0.25, m=0.0),
            'tilt x0.5 only': build2(W, alpha=0.0, sym=0.0, tilt_scale=0.5, m=0.0), 'saved (all, tilt x0)': Wsaved2,
            'all, tilt x0.5': build2(W, tilt_scale=0.5), 'all, tilt x1': build2(W, tilt_scale=1.0)}
VW = variant_weights()
holdT = np.concatenate([To[:, :-1][mtr], Go[:, :-1][mtg]]); tl = tilt_deg(holdT)
print('hold states (train + target), by cube tilt in hand: fraction of steps with a7 > 0 (and mean a7)')
bins = [(0, 3), (3, 6), (6, 10), (10, 15), (15, 25)]
print(f'{"variant":22s} ' + ' '.join(f'{f"{lo}-{hi} deg (n={((tl>=lo)&(tl<hi)).sum()})":>24s}' for lo, hi in bins))
for nm, Wx in VW.items():
    a = policy_act(Wx, holdT)[:, 7]
    print(f'{nm:22s} ' + ' '.join(f'{np.mean(a[(tl>=lo)&(tl<hi)]>0):>14.2f} ({a[(tl>=lo)&(tl<hi)].mean():+.2f})' for lo, hi in bins))

print('\ntarget episode 1 hold (t=110..499): a7>0 fraction by time window and the grip command the integrator would reach (min, mean over window), assuming the recorded states')
for nm, Wx in VW.items():
    a = policy_act(Wx, Go[1, 110:500])[:, 7]
    c = grip_state(a, c0=1.0)
    wins = [(0, 100), (100, 200), (200, 300), (300, 390)]
    print(f'  {nm:22s}: ' + ' | '.join(f't={110+lo}-{110+hi}: a7>0 {np.mean(a[lo:hi]>0):.2f}, c min {c[lo:hi].min():+.1f} mean {c[lo:hi].mean():+.2f}' for lo, hi in wins))
print('   tilt in those windows:', [round(float(tilt_deg(Go[1, 110+lo:110+hi]).mean()), 1) for lo, hi in [(0, 100), (100, 200), (200, 300), (300, 390)]])

# all target episodes: integrator minimum over each episode's hold steps under original vs saved (recorded states)
print('\nper target episode, lifted steps only: a7>0 fraction original -> saved, and fraction of steps where the integrated grip command would be <= 0.2 (original -> saved)')
for i in range(20):
    lifted = Gs[i] > 0
    if lifted.sum() < 30: continue
    ao = policy_act(W, Go[i])[:, 7]; an_ = policy_act(Wsaved2, Go[i])[:, 7]
    co = grip_state(np.where(lifted, ao, 1.0), c0=1.0); cn = grip_state(np.where(lifted, an_, 1.0), c0=1.0)
    print(f'  ep{i:2d}: a7>0 {np.mean(ao[lifted]>0):.2f} -> {np.mean(an_[lifted]>0):.2f} | c<=0.2: {np.mean(co[lifted]<=0.21):.3f} -> {np.mean(cn[lifted]<=0.21):.3f} | c min {co[lifted].min():+.1f} -> {cn[lifted].min():+.1f} | max tilt {tilt_deg(Go[i][lifted]).max():.0f} deg')
```