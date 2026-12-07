HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy closes the gripper on its plunge trigger regardless of the hand's gripper-frame height above the carton, so on the shorter carton the fingers close around its top edge; a veto on closing while rel z > ~4 cm would make the grasp depth follow the carton height.

Fix A as built works as intended on the target plunges (the close would fire 2-3 cm below the shorter carton's top in all cases, instead of 1-5 cm above it in the failures), but it is too intrusive: repurposing h0 unit 170 and h1 unit 137 perturbs joint actions by up to 0.22 (10% of samples > 0.05), and 71% of recorded training hold steps have rel z > 0.04, so a threshold of 4.0 cm sits inside the normal holding range (the edited policy would grasp deeper, but the margin is thin). I will look for an existing h0 unit that already acts mainly on rel z (large |W0[u,2]|·std relative to its other inputs), which could feed the veto unit without destroying a unit, and I will re-examine the hold rel z distribution to choose a threshold with a safer margin (e.g. veto only above ~5 cm, where target failures occurred, and see where contact would then land).

```python
W0 = W['W0']; stdv = np.sqrt(NORM['obs_var']+NORM['epsilon'])
xstd = x.std(0)   # std of normalised inputs over recorded obs
contrib = np.abs(W0) * xstd[None,:]           # per-input contribution scale to pre0
share = contrib[:,2] / contrib.sum(1)
top_u = np.argsort(-share)[:8]
print('h0 units most dominated by rel z: unit, share, W0[u,2], pre0 std, h0 corr with rel z:')
for u in top_u:
    print(f'  {u:3d} share {share[u]:.2f} w {W0[u,2]:+.2f} pre0 std {pre0[:,u].std():.2f} corr(h0,relz) {np.corrcoef(h0[:,u], Oall[:,2])[0,1]:+.2f}')
# hold rel z distribution (training recorded): pct
print('recorded training hold rel z pct 1/5/10/25/50/75/90/95/99:', np.percentile(hold_relz,[1,5,10,25,50,75,90,95,99]).round(3))
# relation between rel z at close and at contact in training (how far the hand sinks while closing, in rel z units)
sink = []
for r in rec_tr:
    e, tc = int(r[0]), int(r[1]); g = TR['phase_first_step'][e][1]
    if g > tc and g-tc < 15: sink.append(TR['obs'][e][tc,2] - TR['obs'][e][g,2])
print('rel z decrease between close command and contact (train) pct 10/50/90:', np.percentile(sink,[10,50,90]).round(4))
# target: rel z at contact for successes/failures
print('target rel z at grasp onset: successes', [round(TG['obs'][e][TG['phase_first_step'][e][1],2],3) for e in range(20) if TG['success'][e] and TG['phase_first_step'][e][1]>0])
print('target rel z at grasp onset: failures ', [round(TG['obs'][e][TG['phase_first_step'][e][1],2],3) for e in range(20) if (not TG['success'][e]) and TG['phase_first_step'][e][1]>0])
```