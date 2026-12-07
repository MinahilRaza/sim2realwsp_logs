HYPOTHESIS: The target gripper's command ramp is about 2.5-3x slower in both directions. In the original policy the slow closing reads as nearly stopped, so the arm's lift latch fires before the fingers reach the carton. Fix A recalibrates the finger-velocity input by that ratio.

Run 70 gives a symmetric train/target ratio of 2.5 for both opening and closing when I take the median over free runs of at least 4 steps. That confirms the symmetric form of the correction. It is lower than the 3.05 I got from peak plateau speeds (0.127 vs 0.041 m/s width speed). The difference is probably because short training runs include acceleration and contact deceleration, while slow target runs are almost entirely at plateau.

To decide which number is the physical ramp ratio, I will restrict to long free runs (at least 6 steps) and take the middle steps only, excluding the first 2 and last 2 steps. If training settles near 0.12-0.127, then 3.05 is the ramp ratio. If it settles near 0.10, a factor around 2.5 better matches what the policy typically saw. Run 67 showed the hold result is insensitive across k = 2-4, so this choice is a calibration detail, not a decisive tuning.

```python
def plateau_mid(O, sign, minrun=6):
    sp=[]; nrun=0
    for e in range(O.shape[0]):
        v=(O[e,:,62]-O[e,:,63])*sign; w=O[e,:,60]-O[e,:,61]
        ok=(v>0.01)&(w>0.008)&(w<0.078)
        t=0
        while t<500:
            if ok[t]:
                u=t
                while u<500 and ok[u]: u+=1
                if u-t>=minrun: sp.extend(v[t+2:u-2].tolist()); nrun+=1
                t=u
            else: t+=1
    return np.array(sp),nrun
for sign,nm in [(1,'opening'),(-1,'closing')]:
    (a,na),(b,nb)=plateau_mid(TRO,sign),plateau_mid(TGO,sign)
    print(nm,'train runs',na,'n',len(a),'median %.4f p75 %.4f'%(np.median(a),np.percentile(a,75)),'| target runs',nb,'median %.4f'%np.median(b),'| ratio median %.2f p75 %.2f'%(np.median(a)/np.median(b),np.percentile(a,75)/np.median(b)))
```