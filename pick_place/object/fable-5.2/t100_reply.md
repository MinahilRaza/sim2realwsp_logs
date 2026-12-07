HYPOTHESIS: The target carton is shorter but not narrower, so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its lowered top edge; the fix must block that narrowing without stopping the finger motion that drives the dive.

The interlock's side effects are small and milder than C3's in the hover after placing (close share 0.47 to 0.41 in the target, where C3 forces 0.00), with arm actions changing by 0.01–0.02 on average. One blemish: in lifted holds, where the interlock should be fully off, 1.2–1.6% of close commands flip to open. That comes from the residual of the soft AND: with one condition true the unit sits at tanh(−2), leaving a −0.18 bias on the gripper output. The near-floor flips in the target are 11 states in three failed episodes with shallow grasps (median 0.7 cm), which is where the interlock is meant to act.

I will sharpen the AND (a = 3, residual −0.025) and move d0 to 0.014 so the effective release stays at about 1.45 cm. Then I re-run the model on the 100 short-carton approaches and the side-effect table, to confirm that aborts stay near 2%, the shallow share stays at zero, and the lifted-hold flips disappear. If so, this is the version to save.

```python
WD2=cand_D(d0=0.014,f_safe=0.035,a=3.0)
print('=== 100 TRAIN initial states, carton shrunk to target height ===')
EV3[('trs','D2')],roD2,depD2=eval_gate3(WD2,tr,MZ_T,'D2 d0=.014 fs=35 a=3',back=18)
# clean band statistic: min half-gap over all steps before the site first gets 1 cm below the top (no conditioning on the 30 mm crossing)
def band_stat(ro_,dep):
    f=ro_['obs'][:,:,60]*1000; mins=[]; d28=[]
    for i in range(f.shape[0]):
        k1=np.where(dep[i]>=1.0)[0]; kk=int(k1[0]) if len(k1) else f.shape[1]
        k0=np.where(dep[i]>=-1.5)[0]; k0=int(k0[0]) if len(k0) else 0
        if kk>k0: mins.append(f[i,k0:kk].min())
        h=np.where(f[i]<=28)[0]; d28.append(dep[i,h[0]] if len(h) else np.nan)
    mins=np.array(mins); d28=np.array(d28)
    return 'min half-gap while site between 1.5 cm above and 1 cm below top: min %.1f p5 %.1f med %.1f | frac < 30 mm: %.2f | depth when half-gap first <= 28 mm: p5 %.2f p10 %.2f med %.2f; frac < 1.75: %.2f'%(mins.min(),np.percentile(mins,5),np.median(mins),(mins<30).mean(),np.nanpercentile(d28,5),np.nanpercentile(d28,10),np.nanmedian(d28),np.nanmean(d28<1.75))
print('D2  :',band_stat(roD2,depD2))
_,roO,depO=eval_gate3(Worig,tr,MZ_T,'orig',back=18,verbose=False); print('orig:',band_stat(roO,depO))
side_effects(WD2,'D2')
```