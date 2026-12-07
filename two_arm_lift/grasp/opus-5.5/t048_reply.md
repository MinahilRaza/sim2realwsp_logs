HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 46 gives the main offline evidence for F1. I ran the target gripper model on the 100 training trajectories, with their arm schedule kept fixed. With the original weights, only 30% of episodes would have robot0's fingers closed (gap < 0.03 m) at robot0's lift start, against 93% with the training gripper. This reproduces the recorded difference (target 30% vs training 51% in recorded gaps, which include the handle-bar width).

Adding a bias of +0.4 to b2[7] restores 90%, +0.5 restores 93%, and +0.6 gives 94%. +0.5 is the smallest bias that matches the training-gripper level, and the 20 target trajectories agree (55% → 85%).

The remaining risk is that the fingers close too early, before the grip site is down on the handle, which would give a high or off-centre grasp. I will now check the geometry at the predicted contact moment, when the modelled gap reaches about 0.025 m. For that step I compare d0 and the grip-site height above its lowest point with the training reference, for several bias values.

F1 is acceptable if, at +0.5, contact happens at a d0 and height close to the training reference.

```python
ezmin_tr=np.array([obs_tr[e,base_tr['onset'][e]:base_tr['onset'][e]+40,56].min() if base_tr['onset'][e]>=0 else np.nan for e in range(100)])
ezmin_tg=np.array([obs_tg[e,base_tg['onset'][e]:base_tg['onset'][e]+40,56].min() if base_tg['onset'][e]>=0 else np.nan for e in range(20)])
d0_tr_all=d0of(obs_tr); d0_tg_all=d0of(obs_tg)
def contact_geom(gs, o, d0a, ezmin, thr=0.025):
    tc=first_below(gs,thr,5); ok=tc>=0
    d=d0a[np.where(ok)[0],tc[ok]]; h=o[np.where(ok)[0],tc[ok],56]-ezmin[ok]
    return np.nanpercentile(d,[10,50,90]), np.nanpercentile(h*1000,[10,50,90]), np.nanmean(h>0.01)
print('reference: TRAIN gripper, orig weights, train trajectories')
ref=sim_gripper(W_orig,obs_tr,0.211,0.318)[0]; r=contact_geom(ref,obs_tr,d0_tr_all,ezmin_tr)
print(f'   d0 p10/50/90 {r[0].round(3)}  height above min (mm) p10/50/90 {r[1].round(1)}  frac >10mm {r[2]:.2f}')
for dlt in [0.0,0.25,0.4,0.5,0.6,0.75]:
    W={k:v.copy() for k,v in W_orig.items()}; W['b2'][7]+=dlt
    a=contact_geom(sim_gripper(W,obs_tr,0.111,0.263)[0],obs_tr,d0_tr_all,ezmin_tr)
    b=contact_geom(sim_gripper(W,obs_tg,0.111,0.263)[0],obs_tg,d0_tg_all,ezmin_tg)
    c=contact_geom(sim_gripper(W,obs_tr,0.211,0.318)[0],obs_tr,d0_tr_all,ezmin_tr)
    print(f'delta {dlt:.2f} | tgt gripper/train traj: d0 {a[0].round(3)} h {a[1].round(1)} >10mm {a[2]:.2f} | tgt gripper/target traj: d0 {b[0].round(3)} h {b[1].round(1)} >10mm {b[2]:.2f} | TRAIN gripper/train traj: d0 {c[0].round(3)} h {c[1].round(1)} >10mm {c[2]:.2f}')
```