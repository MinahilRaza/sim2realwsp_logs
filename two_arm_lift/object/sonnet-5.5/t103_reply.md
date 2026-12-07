HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle, so the outer finger lands on top of the bar (or the inner finger on the rim) about 5 cm inward. The policy then pushes down harder than outward and stays stuck. A secondary effect: it holds the pot about 2.8 cm lower than in training.

E2 adds the pot-on-table condition, and it works. The linear pot-bottom estimate matches the true value (median error 0.02-0.04 cm). The gate is 0.000 in all lifted target states and stays at 0.96/0.89 in stalls. In target states where the gate is on, the gripper is mostly radially inward (2387/2838 states), i.e. real stalls. Where it is on but the gripper is aligned, the command still descends (-7.7 / -6.8 mm/step), so there is no hover trap. Training actions change by 0.027 on average; the target hold height rises by +2.1 cm.

In robot1's stalls the drive overshoots: the vertical command becomes +9 mm/step, a real lift rather than merely cancelling the downward push. Physically I only need to remove the normal force so that the outward push (now 2-3× larger than the downward push) can slide the finger off. So I'll calibrate the band amplitude per robot to make the mean stall command about zero, using about 2,400-2,800 stall states pooled over 10-15 episodes: 1.5 for robot0 and about 1.2 for robot1. I'll then re-run all checks on the resulting E3 and break the training-action change down by phase, to see whether the repurposing cost falls on the approach, the grasp or the hold.

```python
VE3 = {0: UPS[0]*1.5, 1: UPS[1]*1.2}
WE3 = edit_band2(WB, amp=1.0, vecs=VE3)
report(WE3, 'E3')
for r in (0,1):
    for nm_, mm in [('stalled', stalled_mask(tg, r))]:
        Ox = tg['obs'][mm]; Ox = Ox[rng_.choice(len(Ox),150,replace=False)]
        inward = -(Ox[:,13+3*r:15+3*r]); uin = inward/np.linalg.norm(inward,axis=-1,keepdims=True)
        for nmw, Wx in [('orig',orig),('E2',WE2),('E3',WE3)]:
            cw = cart_of(Ox, policy_act(Wx,Ox), r)
            print(f' r{r} {nm_} {nmw}: z {cw[:,2].mean()*1000:+.1f} out {-(cw[:,:2]*uin).sum(-1).mean()*1000:+.1f}', end=';')
    print()
# train change by phase
O_ = tr['obs']; ph_ = tr['phases']
cats = {'approach t<40 no grasp': (np.arange(500)[None,:]<40)&~ph_[...,2]&~ph_[...,3],
        'grasped not lifted': (ph_[...,2]|ph_[...,3])&~ph_[...,4], 'lifted': ph_[...,4], 'other': None}
cats['other'] = ~(cats['approach t<40 no grasp']|cats['grasped not lifted']|cats['lifted'])
for k_, mm in cats.items():
    Ox = O_[mm][::7]
    d_ = np.abs(policy_act(WE3,Ox)-policy_act(orig,Ox))
    print(f'TR {k_:24s} n {mm.sum():6d} mean|da| arm {d_[:,[0,1,2,3,4,5,6,8,9,10,11,12,13,14]].mean():.3f} grip {d_[:,[7,15]].mean():.3f} p95 {np.percentile(d_,95):.3f}')
print('E3 TG', cross_stats(eval_weights_model(WE3, tg, range(20))[0]))
print('E3 TR', cross_stats(eval_weights_model(WE3, tr, range(40))[0]))
```