HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 71 shows that the network's finger-gap perception is smooth and context-dependent, not a step.
- **No clean gap gate exists.** The most gap-sensitive units (249, 147, 165) change roughly linearly over gaps 0.08-0.02, and their level depends far more on phase (pre-grasp vs hold) than on gap. A gate that holds a pre-shape aperture would need gains around 1.7, which would turn the phase variance of those units into offsets of ±1. I drop the pre-shape idea.
- **The policy reinforces its own closing.** The original a7 rises as the fingers close, from -0.43 at gap 0.08 to -0.19 at 0.022, so once closing has started it tends to continue.

My hover estimate assumed the arm trajectory stays as recorded. In training, though, the arms drive down while robot0's fingers are moving (-0.75 mm/step). If the policy reacts to closing fingers by finishing its descent, an early close during a hover would pull the grip site down onto the handle, and F1g's hover risk would be smaller than estimated.

I will test this counterfactually. In hover windows (long-lead training episodes and target successes seeds 1, 5, 6), I replace robot0's finger readings with the modelled F1g closing trajectory and measure robot0's predicted vertical and toward-handle drive against the recorded readings. A clearly stronger downward or toward-handle drive would mean the arm completes the descent during the early close.

```python
gs_g, _ = sim_gripper(Wbest, obs_tr, 0.111, 0.263); gs_g_tg,_=sim_gripper(Wbest,obs_tg,0.111,0.263)
def with_sim_fingers(O, gs):
    o=O.copy(); s=gs/2; o[...,65]=np.r_[s[:,:1]*0+O[:,:1,65], s[:,:-1]].reshape(s.shape) if False else np.concatenate([O[:,:1,65],s[:,:-1]],axis=1)
    o[...,66]=-o[...,65]; v=np.diff(np.concatenate([O[:,:1,65],o[:,:,65]],axis=1),axis=1)/0.05; v=np.concatenate([v[:,1:],v[:,-1:]],axis=1)
    o[...,67]=v; o[...,68]=-v; return o
O_sim_tr=with_sim_fingers(obs_tr,gs_g); O_sim_tg=with_sim_fingers(obs_tg,gs_g_tg)
print('check sim obs gap vs model gap (train ep0, t=30..40):', gap(O_sim_tr[0,30:40]).round(3), gs_g[0,29:39].round(3))
def toward(o,pa):
    aw,d=away_drive(o,pa); return -aw, d[...,2]
# hover windows: train hover episodes, from F1g onset to orig onset
hw=np.zeros((100,500),bool)
for e in np.where(hov_ep)[0]: hw[e,on_g[e]:base_tr['onset'][e]]=True
for nm,O in [('recorded fingers',obs_tr),('F1g-sim fingers',O_sim_tr)]:
    pa=pre_out(Wbest,O); tw,dz_=toward(O,pa)
    print(f'TRAIN hover windows ({nm:16s}) n={hw.sum()}: toward-handle {tw[hw].mean():+.3f} mm/step, vertical {dz_[hw].mean():+.3f} mm/step')
hw_tg=np.zeros((20,500),bool)
for i,s in enumerate(seeds_tg):
    if s in (1,5,6):
        a=onset(pre_out(Wbest,obs_tg)[i:i+1,:,7],d0of(obs_tg)[i:i+1])[0]; hw_tg[i,a:base_tg['onset'][i]]=True
for nm,O in [('recorded fingers',obs_tg),('F1g-sim fingers',O_sim_tg)]:
    pa=pre_out(Wbest,O); tw,dz_=toward(O,pa)
    print(f'TARGET seeds 1,5,6 hover ({nm:16s}) n={hw_tg.sum()}: toward-handle {tw[hw_tg].mean():+.3f}, vertical {dz_[hw_tg].mean():+.3f}')
# normal-lead windows for reference
nw=np.zeros((100,500),bool)
for e in np.where(nrm_ep&(lead>=2))[0]: nw[e,on_g[e]:base_tr['onset'][e]+5]=True
for nm,O in [('recorded fingers',obs_tr),('F1g-sim fingers',O_sim_tr)]:
    pa=pre_out(Wbest,O); tw,dz_=toward(O,pa)
    print(f'TRAIN normal windows ({nm:16s}) n={nw.sum()}: toward-handle {tw[nw].mean():+.3f}, vertical {dz_[nw].mean():+.3f}')
```