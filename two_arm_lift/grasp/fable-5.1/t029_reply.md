HYPOTHESIS: The network's lift trigger is mainly a "robot0 fingers have stopped" detector on the finger-velocity input plus arm/time cues; the half-speed target gripper makes slowly closing fingers read as stopped, so robot0 lifts before the fingers close on the handle; recalibrating the finger-velocity reading on the hidden units that implement the stop detector (k≈4 on 30 units with no early-approach role) fixes the lift timing with far smaller side effects than the uniform rescaling.

The selective edit (30 units, k=4) matches the uniform k=2.5-3 edits on the pre-contact lift metric (min +1.9, mean 6.9, no episode with net premature lift) while reducing the early-approach deviation 8-fold (−0.05 rad vs −0.41) and the training action changes by 2-3× (approach 0.031, closing 0.018, hold 0.007), with the post-contact lift essentially intact (−3.74 vs −4.08). Before switching the saved edit, I check (a) a two-tier variant that also gives the dual-function units a mild k=2 (covering more of the pathway for unseen states), (b) the hold-phase slip response for the selective edits, and (c) the per-step lift/joint-1 traces on seeds 65, 72, 79 for the selective k=4 edit. I will then save the best variant.

```python
tierB = R[(R.L>0.15)&(R.A_abs>=0.004)].unit.values
print('tier B units', list(tierB))
def edit_two_tier(kA,kB):
    Wd=edit_sel(kA, sel_units)
    for i in tierB:
        for jc in cols:
            Wd['b0'][i]+=W['W0'][i,jc]*(kB-1)*mu[jc]/np.sqrt(var[jc]+eps); Wd['W0'][i,jc]=kB*W['W0'][i,jc]
    return Wd
report('two-tier A4 B2', edit_two_tier(4.0,2.0))
report('two-tier A4 B1.5', edit_two_tier(4.0,1.5))
report('two-tier A3 B2', edit_two_tier(3.0,2.0))
# hold-phase slip response
def slip_report(label,Wd):
    for nm,obs,M in [('train',tr['obs'],M_tr),('target',tg['obs'],M_tg)]:
        E=obs.shape[0]; A0=act(W,obs.reshape(-1,119)).reshape(E,500,16); Ak=act(Wd,obs.reshape(-1,119)).reshape(E,500,16)
        qv=fld(obs,'robot0_gripper_qvel')[...,0]; sl=(M==2)&(np.abs(qv)>0.02); d=Ak-A0
        print(f'   {label} {nm} hold slips n={sl.sum()}: mean|da| {np.abs(d[sl]).mean():.3f} grip0 flips {(np.sign(Ak[sl][:,7])!=np.sign(A0[sl][:,7])).mean():.3f} a0grip orig {A0[sl][:,7].mean():.2f} new {Ak[sl][:,7].mean():.2f} j1 orig {A0[sl][:,1].mean():.2f} new {Ak[sl][:,1].mean():.2f}')
slip_report('selective k=4', edit_sel(4.0,sel_units)); slip_report('two-tier A4B2', edit_two_tier(4.0,2.0)); slip_report('uniform 2.5', edit_qvel(2.5))
Ws=edit_sel(4.0,sel_units)
for s in [65,72,79]:
    j=list(seeds_tg).index(s); c=int(T_tg.close0[j]); ct=contact_step(tg['obs'],j,T_tg); o=tg['obs'][j][c:ct+4]
    a0=act(W,o); a1=act(Ws,o)
    print(f'seed {s} steps {c}-{ct+3}: orig j1 ', np.round(a0[:,1],2))
    print(f'               sel k=4 j1 ', np.round(a1[:,1],2), ' (contact at idx', ct-c, ')')
```