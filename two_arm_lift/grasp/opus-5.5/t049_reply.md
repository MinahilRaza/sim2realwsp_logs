HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 47 measured where robot0's grip site is at the modelled moment of finger contact (gap 0.025 m), given as its height above the lowest point of the grasp descent.
- **Training reference:** median 0.4 mm, none above 10 mm, so contact happens at the bottom.
- **Target gripper, original weights:** median 8.3 mm and 37% above 10 mm on the training trajectories. Contact comes after the arm has started rising, which is the failure mechanism.
- **With the bias:** +0.25 gives median 3.3 mm (9% above 10 mm), +0.4 gives 1.8 mm (10%), +0.5 gives 1.2 mm (15%), and the p90 grows to 18-25 mm at larger biases.

The growing upper tail at larger biases suggests that some contacts now come too early, before the arm reaches the bottom. Height alone cannot tell early from late.

I will separate the two by timing: contact before the lowest-point step with height above 5 mm counts as early, contact after it with height above 5 mm as late. I will use finer bias steps to find where the early/late trade-off is balanced. That point should be near the physically predicted lead of about 5 steps, and I expect late contacts to drop sharply up to +0.3-0.4 while early contacts grow slowly.

```python
def tmin_of(o, on):
    out=np.full(o.shape[0],-1)
    for e in range(o.shape[0]):
        if on[e]<0: continue
        out[e]=on[e]+int(np.argmin(o[e,on[e]:on[e]+40,56]))
    return out
tm_tr=tmin_of(obs_tr,base_tr['onset']); tm_tg=tmin_of(obs_tg,base_tg['onset'])
def early_late(gs, o, tm, ezmin, thr=0.025, hthr=0.005):
    tc=first_below(gs,thr,5); ok=(tc>=0)&(tm>=0); idx=np.where(ok)[0]
    h=o[idx,tc[ok],56]-ezmin[ok]; dt=tc[ok]-tm[ok]
    early=np.mean((dt<0)&(h>hthr)); late=np.mean((dt>0)&(h>hthr)); good=1-early-late
    nev=np.mean(~(tc>=0)[tm>=0])
    return early, late, good, np.median(dt), nev
r=early_late(ref,obs_tr,tm_tr,ezmin_tr); print(f'REFERENCE train gripper orig: early {r[0]:.2f} late {r[1]:.2f} good {r[2]:.2f} median(contact - lowest) {r[3]:.1f} steps, never {r[4]:.2f}')
rows=[]
for dlt in [0.0,0.15,0.25,0.3,0.35,0.4,0.5,0.6]:
    W={k:v.copy() for k,v in W_orig.items()}; W['b2'][7]+=dlt
    a=early_late(sim_gripper(W,obs_tr,0.111,0.263)[0],obs_tr,tm_tr,ezmin_tr)
    b=early_late(sim_gripper(W,obs_tg,0.111,0.263)[0],obs_tg,tm_tg,ezmin_tg)
    c=early_late(sim_gripper(W,obs_tr,0.211,0.318)[0],obs_tr,tm_tr,ezmin_tr)
    rows.append(dict(delta=dlt, tgG_trT_early=a[0], tgG_trT_late=a[1], tgG_trT_good=a[2], tgG_trT_dt=a[3], tgG_tgT_early=b[0], tgG_tgT_late=b[1], tgG_tgT_good=b[2], trG_trT_early=c[0], trG_trT_late=c[1], trG_trT_good=c[2], trG_dt=c[3]))
print(pd.DataFrame(rows).round(2).to_string())
```