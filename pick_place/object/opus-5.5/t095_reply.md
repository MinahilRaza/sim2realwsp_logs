HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

The seed list indicates that, in the target environment, successes were the common class. Seeds 0-12 contain 10 successes and 3 failures, and the remaining 7 failures come from seeds 13-40, so the base target success rate is roughly 31/41 ≈ 75% (±7%), not 34%. The data also show a sharp depth dependence. Every target episode whose first close was 0-2 cm below the carton top failed (6/6), and every one at 2 cm or deeper succeeded (5/5). Closes above the top succeed about half the time, which suggests they regrasp, and about 75% after correcting for the 50/50 selection. All 10 target failures are grasp failures.

So the surrogate "good" fraction underestimates success, but the depth distribution is the right lever. I will turn the surrogate's first-close depths into predicted success with this calibration and compare F2 at several perceived shifts, including the geometric 3.7 cm. I will also check how much carry clearance the training episodes have over the bin walls, because F2 carries the hand Delta lower.

```python
def ptab_tg(d):  # calibrated from target data (selection-corrected for d<0), conservative
    d = np.where(np.isnan(d), -1, d)
    return np.select([d<0, d<0.015, d<0.02, d<0.07], [0.75, 0.05, 0.4, 0.95], 0.85)
def ptab_tr(d):
    d = np.where(np.isnan(d), -1, d)
    return np.select([d<0, d<0.015, d<0.02, d<0.04, d<0.07], [0.95, 0.83, 0.4, 0.9, 0.7], 0.85)
def sweep_line(Wc, lab):
    out=[]
    for geom, top, dzm, pt in [('target',TOP_TG,-0.0185,ptab_tg),('train',TOP_TR,0.0,ptab_tr)]:
        res=surrogate2(Wc,Oo,Oa,5,190,top,dz_milk=dzm); d=res[:,1]
        bins_c=np.histogram(np.where(np.isnan(d),-1,d),[-9,0,0.015,0.02,0.04,0.07,9])[0]/100
        out.append(f"{geom}: P^={pt(d).mean():.2f} med {100*np.nanmedian(d):.1f}cm bins<0/<1.5/<2/<4/<7/>7 {np.round(bins_c,2).tolist()} step {np.nanmedian(res[:,0]):.0f}")
    print(f"{lab:16s}", ' || '.join(out))
sweep_line(W_orig, 'BASE')
for Dh in [0.037, 0.046, 0.055, 0.065, 0.075]:
    sweep_line(build_F2(W_orig, dq=dq_mn.mean(0)*Dh/0.01, dzh=Dh, dzm=0.0185), f'F2 dzh={Dh}')
sweep_line(build_F2(W_orig, dq=dq_mn.mean(0)*0.055/0.01, dzh=0.055, dzm=0.0275), 'F2 .055 s=.0275')
rc_tr = release_clearance(tr, 0.081); 
print('train carry crossing: min carton-bottom height above floor while crossing between bins (cm): p5/p25/med', np.round(100*np.nanpercentile(rc_tr[:,2],[5,25,50]),1))
rc_tg = release_clearance(tg, 0.062); print('target successes crossing clearance (cm) p5/med', np.round(100*np.nanpercentile(rc_tg[:,2],[5,50]),1))
```