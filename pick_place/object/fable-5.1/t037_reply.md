HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy closes the gripper on its velocity-state plunge trigger regardless of the hand's gripper-frame height above the carton, so on the shorter carton the fingers close at its top edge; the saved veto (no closing while rel z > 4.0 cm with open fingers) makes contact land at ~2-3.5 cm in both environments.

Fix C (amplifying the policy's own rel-z pathway) is a clear negative: even an 8× gain on the 12 most rel-z-driven units does not delay the close at all on the target plunges (still fires at rel z 0.05-0.09) while distorting joint commands by up to 1.8 — confirming that the close is driven by the velocity state and that no rescaling of existing units yields a height condition; the gated comparator is therefore the justified choice. I will run a final validation of the saved tensors (shapes, equality with the built edit, the unit-replacement cost on fingers-closed holds, the veto table by phase, and the step-0…30 behaviour on target episodes), update the notes with the alternatives' numbers, and then finish.

```python
Wc = current_weights()
print('shapes ok:', all(Wc[k].shape == SHAPES[k] for k in NAMES), '| equals built WA4:', all(np.allclose(Wc[k], WA4[k]) for k in NAMES))
ac = policy_act(Wc, Oall)
# veto table by phase: fraction of steps where edited a7<0 while original a7>0, split by fingers open/closed
closed = qavg < 0.034; openf = qavg > 0.036
for l in ['pre','plunge','grasp','lift','carry','done']:
    m = labs==l
    sup_open = ((ac[:,7]<0)&(a_base[:,7]>0)&m&openf).sum(); sup_closed = ((ac[:,7]<0)&(a_base[:,7]>0)&m&closed).sum()
    print(f'  {l:7s} n={m.sum():5d}: closes suppressed with fingers open {sup_open:5d}, with fingers closed {sup_closed:3d}; joint |delta| max {np.abs(ac[m,:7]-a_base[m,:7]).max():.3f}')
# early steps of target episodes
early = TG['obs'][:, :30].reshape(-1,64); ae = policy_act(Wc, early); a0e = policy_act(W, early)
print('target steps 0-29: edited a7 all <=0? %s; joint |delta| max %.3f' % ((ae[:,7] <= 0).all(), np.abs(ae[:,:7]-a0e[:,:7]).max()))
# hold states (fingers closed) in train+target: grip output difference
hm = closed & np.array([l in ('grasp','lift','carry') for l in labs])
print('fingers-closed hold states: max |delta a7| %.3f, sign flips %d of %d' % (np.abs(ac[hm,7]-a_base[hm,7]).max(), ((np.sign(ac[hm,7])!=np.sign(a_base[hm,7]))&(np.abs(ac[hm,7]-a_base[hm,7])>0.2)).sum(), hm.sum()))
with open('/work/notes.md','a') as f:
    f.write("""
## Alternatives compared (numbers)
- Fix B global grip bias: -1.0 -> delays 0-19 steps (erratic), hold open frac 0.197 (orig 0.093); -1.5 -> hold open 0.252. Rejected.
- Fix C scale W0[:,2] (rel z) x3/x5/x8 on 12 most rel-z-driven units: NO delay of close on target plunges (fires at rel z 0.05-0.09),
  joint |delta| max 1.07/1.47/1.78. Rejected: close is velocity-state driven, own pathway cannot be rescaled into a height rule.
- Fix A (saved): with fingers open the policy still commands descent in 88-97% of plunge-like states at rel z 0.04-0.09 (-2.6..-3.6 mm/step),
  so hand sinks to threshold, then closes; contact predicted at rel z ~0.02-0.035 (all 10 target successes had 0.023-0.036).
## Final: /work/edited == /work/best_1 (fix A, alpha=100, beta=2, C=10, thr=0.040, k=2.5, units h0:170, h1:137), saved in code run 34.
""")
print('notes updated')
```