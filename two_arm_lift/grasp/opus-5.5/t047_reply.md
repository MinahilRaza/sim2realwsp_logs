HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 45 is decisive about the lift timing. In training, while robot0's fingers are still moving at gap < 0.05, both arms drive down: robot0 z -0.75, robot1 z -0.92 mm/step. In the target, in the same finger states, both arms already drive up: robot0 +0.87, robot1 +0.78. The lift schedule has moved on while robot0's fingers lag.

F2 (finger-velocity inputs × 1.9) brakes only robot0 (z +0.87 → -0.01), while robot1 keeps lifting (+0.78 → +0.66). That would tilt the pot, so F2 is the weaker fix. F1, closing earlier, restores the synchrony between the two grippers and hence the training-time relation between finger state and arm schedule.

To check F1 over many initial states, I will run my target gripper model on all 100 training trajectories, using their arm schedule, and on the 20 target trajectories. I will measure the predicted gap at robot0's lift start, defined as 3 mm above its lowest grip-site height after close onset. I also measure the lead of robot0's close onset over robot1's.

F1 is supported if, with bias around 0.5, the share of episodes whose gap is below 0.03 at lift start returns from low to near the training value.

```python
def lift_start(o, on):
    out=np.full(o.shape[0],-1)
    for e in range(o.shape[0]):
        if on[e]<0: continue
        ez=o[e,:,56]; seg=ez[on[e]:on[e]+40]; tm=on[e]+int(np.argmin(seg))
        up=np.where(ez[tm:]-ez[tm]>0.003)[0]; out[e]=tm+up[0] if len(up) else -1
    return out
ls_tr=lift_start(obs_tr, base_tr['onset']); ls_tg=lift_start(obs_tg, base_tg['onset'])
def gap_at(g, ts):
    return np.array([g[e,t] if t>=0 else np.nan for e,t in enumerate(ts)])
def onset1(pa, o):
    d1=np.linalg.norm(o[...,16:19],axis=-1); return onset(pa[...,15], d1)
on1_tr=onset1(base_tr['pa'],obs_tr); on1_tg=onset1(base_tg['pa'],obs_tg)
print('robot1-minus-robot0 close onset (train, recorded) med/p10/p90:', np.percentile((on1_tr-base_tr['onset'])[(on1_tr>=0)&(base_tr['onset']>=0)],[50,10,90]))
g_rec_tr=gap_at(rec_gap_tr,ls_tr); g_rec_tg=gap_at(rec_gap_tg,ls_tg)
print(f'RECORDED gap at robot0 lift start: train med {np.nanmedian(g_rec_tr):.3f}, frac<0.03 {np.nanmean(g_rec_tr<0.03):.2f} | target med {np.nanmedian(g_rec_tg):.3f}, frac<0.03 {np.nanmean(g_rec_tg<0.03):.2f}')
rows=[]
for dlt in [0.0,0.25,0.4,0.5,0.6,0.75]:
    W={k:v.copy() for k,v in W_orig.items()}; W['b2'][7]+=dlt
    g_tgm_trobs,_=sim_gripper(W,obs_tr,0.111,0.263)   # target gripper on training trajectories
    g_trm_trobs,_=sim_gripper(W,obs_tr,0.211,0.318)   # training gripper on training trajectories
    g_tgm_tgobs,_=sim_gripper(W,obs_tg,0.111,0.263)
    a=gap_at(g_tgm_trobs,ls_tr); b=gap_at(g_trm_trobs,ls_tr); c=gap_at(g_tgm_tgobs,ls_tg)
    # gap 'arrival' at contact range: steps between reaching 0.035 and lift start (negative = closed before lift)
    t35=first_below(g_tgm_trobs,0.035,5); lead=ls_tr-t35; okl=(ls_tr>=0)&(t35>=0)
    rows.append(dict(delta=dlt, tgGrip_trObs_med=np.nanmedian(a), tgGrip_trObs_frac03=np.nanmean(a<0.03), tgGrip_trObs_frac04=np.nanmean(a<0.04),
                     tgGrip_trObs_lead_med=np.median(lead[okl]), trGrip_trObs_med=np.nanmedian(b), trGrip_trObs_frac03=np.nanmean(b<0.03),
                     tgGrip_tgObs_med=np.nanmedian(c), tgGrip_tgObs_frac03=np.nanmean(c<0.03)))
print(pd.DataFrame(rows).round(3).to_string())
```