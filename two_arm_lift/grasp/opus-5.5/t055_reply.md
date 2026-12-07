HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 53 shows that the gated anticipation keeps all of the constant bias's timing benefits. For F1g with units 202+31:
- **Timing:** median lead 6 steps; 93% of training trajectories and 95% of target trajectories are predicted closed by lift start; 2.1% late contacts.
- **Retries restored:** the policy's re-open commands when closed on nothing return almost exactly to the original level (27.0% vs 27.5% in the target, 6.1% vs 6.1% in training). The constant bias had cut them to 7.7% / 0.9%.
- **Hold phase:** open commands while holding stay at the original rare level (0.1-0.2%).

So F1g is preferable to F1. Before adopting it, I will check how the gate behaves in each situation, in both environments: the offset it adds while approaching, near the handle before onset, during closing, while holding, and when closed on nothing. I will also examine the predicted early contacts, meaning their height and d0, to see whether they are near-misses or real risks.

F1g is supported if the offset is about 0.5 near the handle while open, about 0 while holding, and the same in both environments, and if early contacts are mostly a few millimetres above the lowest point.

```python
Wg=cands['F1g u202+31']
def offset(W, o): return pre_out(W,o)[...,7]-pre_out(W_orig,o)[...,7]
off_tr=offset(Wg,obs_tr); off_tg=offset(Wg,obs_tg)
for nm,o,ph,off,on in [('train',obs_tr,ph_tr,off_tr,base_tr['onset']),('target',obs_tg,ph_tg,off_tg,base_tg['onset'])]:
    d0=d0of(o); g=gap(o); pre=np.arange(500)[None,:]<np.where(on>=0,on,500)[:,None]
    groups={'approach pre-onset d0>=.06':pre&(d0>=0.06),'near pre-onset d0<.06':pre&(d0<0.06),'closing window':closing_window(o,ph,on),
            'grasp0 & lift (hold)':ph[...,2]&ph[...,4],'closed on nothing':(~pre)&(g<0.01)&(~ph[...,2]),'post-onset open gap>.06 no grasp':(~pre)&(g>0.06)&(~ph[...,2])}
    print(f'== {nm}: gated offset added to a7 pre-activation, p10/median/p90')
    for k,m in groups.items(): print(f'   {k:34s} n={m.sum():6d}  {np.percentile(off[m],[10,50,90]).round(2)}')
# early contacts detail (target gripper on train trajectories)
gs=sim_gripper(Wg,obs_tr,0.111,0.263)[0]; tc=first_below(gs,0.025,5); ok=(tc>=0)&(tm_tr>=0); idx=np.where(ok)[0]
h=(obs_tr[idx,tc[ok],56]-ezmin_tr[ok])*1000; dt=tc[ok]-tm_tr[ok]; dd=d0_tr_all[idx,tc[ok]]
e_=(dt<0)&(h>5)
print('early contacts (F1g, tgt gripper, train traj): n', e_.sum(), 'height mm', np.sort(h[e_]).round(1), 'd0', np.sort(dd[e_]).round(3))
print('their train success:', tr['success'][idx[e_]].mean().round(2), ' all-episode train success', tr['success'].mean())
```