HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower). The policy's dip-and-close grasp depth is set by absolute arm height, so its first closure lands on or above the short carton's top, and recovery through slow retries often fails.

The kinematic approach model reproduces recorded training closures: 49 of 50 found, step error +1.1 ± 4.5 and height error +0.6 mm. The height error sd is 12.5 mm, inflated by a few outliers (e.g. 3.6 cm in episode 6), so I'll judge edits by paired, median comparisons on the same starting states. Next I'll validate a longer horizon, starting at step 30 and rolling until closure, in both environments with the original weights. For the target, that means checking that the model reproduces the too-high first closure seen in the data. Then I'll run the same start states with the Δ = 3.7 cm edit. The expected result is closure about 3.5-3.7 cm lower in absolute terms, about 3-4 cm above the short carton's centre, inside its graspable body, against 6-9 cm originally.

```python
def closure_stats(d, eps, W, t0=30, N=140):
    out=[]
    for e in eps:
        o=d['obs'][e]; a=d['actions'][e]; g=o[:,60]-o[:,61]; tc=np.argmax((g<0.06)&(np.arange(500)>30))
        Zr,GOr,Ar=rollout(W,o,a,t0,N,shift=1); k=np.argmax((GOr<0.06)&(np.arange(N)>0))
        zc=o[t0,9]
        out.append((e, tc, o[tc,51]-zc if tc>0 else np.nan, t0+k if k>0 else -1, (Zr[k]-zc) if k>0 else np.nan, (Zr[k:k+10].min()-zc) if k>0 else np.nan))
    return np.array(out)
rtr=closure_stats(tr, range(0,100,4), W_orig)
print('TRAIN orig: rec close step med %.0f, rec dz med %.4f | model step med %.0f, model dz med %.4f, model dip-bottom dz med %.4f'%(np.nanmedian(rtr[:,1]),np.nanmedian(rtr[:,2]),np.median(rtr[rtr[:,3]>0,3]),np.nanmedian(rtr[:,4]),np.nanmedian(rtr[:,5])))
print('paired dz err median %.4f, MAD %.4f'%(np.nanmedian(rtr[:,4]-rtr[:,2]), np.nanmedian(np.abs(rtr[:,4]-rtr[:,2]))))
rtg=closure_stats(tg, range(20), W_orig)
rtgE=closure_stats(tg, range(20), WE)
print('TARGET orig: rec dz med %.4f | model dz med %.4f dip %.4f; paired err med %.4f MAD %.4f'%(np.nanmedian(rtg[:,2]),np.nanmedian(rtg[:,4]),np.nanmedian(rtg[:,5]),np.nanmedian(rtg[:,4]-rtg[:,2]),np.nanmedian(np.abs(rtg[:,4]-rtg[:,2]))))
print('TARGET edit: model close step med %.0f, dz med %.4f, dip %.4f'%(np.median(rtgE[rtgE[:,3]>0,3]), np.nanmedian(rtgE[:,4]), np.nanmedian(rtgE[:,5])))
print(' seed | rec step dz | orig model step dz | edit model step dz dip')
for i in range(20): print(seeds_tg[i], rtg[i,1], round(rtg[i,2],4), '|', rtg[i,3], round(rtg[i,4],4), '|', rtgE[i,3], round(rtgE[i,4],4), round(rtgE[i,5],4))
```