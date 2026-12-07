HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower). The policy's dip-and-close grasp depth is set by absolute arm height, so its first closure lands on or above the short carton's top, and recovery through slow retries often fails.

The approach model reproduces recorded target closures well: paired median error −2 mm, MAD 3.9 mm, with original-weight closures at 7.2 cm above the short carton's centre, where its top is at about +6.2 cm, so they land above the top. With the Δ = 3.7 cm edit, the modelled closure drops to a median 5.5 cm above the centre, but some seeds close early and high (6, 8, 15). My closure metric (opening < 6 cm) also catches the small pre-closure "twitches" the policy makes, so it is not a clean grasp-height measure. I'll switch to "opening reaches 4.7 cm", where the fingers would meet the carton body, and express the result as depth below the carton top (top at +8.1 cm in training, +6.24 cm in the target). Then I'll sweep Δ (0, 3.0, 3.7, 4.5, 5.5 cm) to get the dose-response. The fix is on track if some Δ near 3.7 makes the target depth-below-top distribution match training's under the original weights.

```python
def grasp_depth(d, eps, W, top, t0=30, N=150, thr=0.047):
    out=[]
    for e in eps:
        o=d['obs'][e]; a=d['actions'][e]
        Zr,GOr,Ar=rollout(W,o,a,t0,N,shift=1); k=np.argmax((GOr<thr)&(np.arange(N)>0))
        out.append((t0+k if k>0 else -1, (Zr[k]-o[t0,9]-top) if k>0 else np.nan))
    return np.array(out)
gd_tr=grasp_depth(tr, range(0,100,4), W_orig, 0.081)
print('TRAIN orig: step med %.0f, depth below top: med %.4f q25 %.4f q75 %.4f'%(np.median(gd_tr[:,0]), np.nanmedian(gd_tr[:,1]), np.nanpercentile(gd_tr[:,1],25), np.nanpercentile(gd_tr[:,1],75)))
# recorded training depth at first opening<0.047
rec=[]
for e in range(100):
    o=tr['obs'][e]; g=o[:,60]-o[:,61]; k=np.argmax((g<0.047)&(np.arange(500)>30)); rec.append(o[k,51]-o[k,9]-0.081)
print('TRAIN recorded depth below top med %.4f q25 %.4f q75 %.4f'%(np.median(rec),np.percentile(rec,25),np.percentile(rec,75)))
DEP={}
for Dl in [0.0, 0.030, 0.037, 0.045, 0.055]:
    Wd,_=build_edit(Dl, 0.0184 if Dl>0 else 0.0)
    gd=grasp_depth(tg, range(20), Wd, 0.0624); DEP[Dl]=gd
    print('TARGET Delta %.3f: step med %.0f, depth below top med %.4f q25 %.4f q75 %.4f, frac depth>0.015 below top: %.2f'%(Dl, np.median(gd[gd[:,0]>0,0]), np.nanmedian(gd[:,1]), np.nanpercentile(gd[:,1],25), np.nanpercentile(gd[:,1],75), np.nanmean(gd[:,1]<-0.015)))
```