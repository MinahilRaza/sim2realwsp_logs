HYPOTHESIS: The 1.2x larger target pot puts the handle bar 2.8 cm higher and 1.4 cm farther out. The policy's coordinated feedforward reach (outward and down together, calibrated for an 8 cm drop) brings the fingers to bar height about 10 steps too early and about 3 cm too far inward. Its configuration-based height set point is also 2.8 cm too low, which keeps it pressing on the bar and later holds the pot too low.

Run 72 showed an added outward drive barely improves radial progress, because the policy's own feedback largely cancels it. Combined with the upward drive, it causes many arms to hover (up to 45-70%). Hand-built output drives fight the network and are fragile. The best combinations only reduce the predicted stuck rate from about 0.3 to about 0.2.

I'll therefore build the fix around the principled part: a size-gated perception shift of the arm configuration by the extra handle height. That restores the learned height set point (hold height, and gentler contact at the end of the descent). I'll consider a small gated upward drive only as an optional add-on.

Next I'll quantify, in the model, how much a moderate drive adds on top of the configuration shift. I'll also check that the cos/sin linearisation needed to gate the shift by the pot-size cue reproduces the exact perceived-observation actions on recorded states.

```python
# (1) model: qshift alone vs qshift + partial drive
for fz in [0.0, 0.5, 0.75]:
    P = run_paths2(tg, range(20), (0.42*fz, 0.60*fz), 0.0, T=61, qshift=0.028)
    print(f'TARGET qshift + drive {fz:.2f}', cross_stats(P))
# (2) linearised gated perception vs exact (cue computed from obs)
def cue(o): return (o[...,9]+o[...,12])/2 - o[...,2] - 0.060
SINBAR = {r: np.sin(tr['obs'][...,19+50*r:26+50*r]).reshape(-1,7).mean(0) for r in (0,1)}
COSBAR = {r: np.cos(tr['obs'][...,19+50*r:26+50*r]).reshape(-1,7).mean(0) for r in (0,1)}
def perceive_gated_lin(o):
    o = o.copy(); dz = 2*cue(o)[...,None]; k = dz/0.028
    for r in (0,1):
        b=50*r; d = DQ[r]*k
        o[...,19+b:26+b] -= d
        o[...,26+b:33+b] += d*SINBAR[r]      # cos(q-d) ~ cos q + d sin qbar
        o[...,33+b:40+b] -= d*COSBAR[r]      # sin(q-d) ~ sin q - d cos qbar
        o[...,56+b] -= dz[...,0]
    return o
def perceive_gated_exact(o):
    o = o.copy(); dz = 2*cue(o)[...,None]; k = dz/0.028
    for r in (0,1):
        b=50*r; q = o[...,19+b:26+b] - DQ[r]*k
        o[...,19+b:26+b]=q; o[...,26+b:33+b]=np.cos(q); o[...,33+b:40+b]=np.sin(q); o[...,56+b] -= dz[...,0]
    return o
for nm,D in [('TRAIN',tr),('TARGET',tg)]:
    O_ = D['obs'].reshape(-1,119)[::7]
    c_ = cue(O_); print(nm,'cue mean %.4f sd %.4f p5 %.4f p95 %.4f' % (c_.mean(), c_.std(), np.percentile(c_,5), np.percentile(c_,95)))
    a0 = policy_act(Wc,O_); ae = policy_act(Wc, perceive_gated_exact(O_)); al = policy_act(Wc, perceive_gated_lin(O_))
    print('   |a_exact - a_orig| mean %.4f ; |a_lin - a_exact| mean %.4f max %.4f' % (np.abs(ae-a0)[:,list(range(7))+list(range(8,15))].mean(), np.abs(al-ae).mean(), np.abs(al-ae).max()))
```