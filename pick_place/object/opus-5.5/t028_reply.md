HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower). The policy's dip-and-close grasp depth is set by absolute arm height, so its first closure lands on or above the short carton's top, and recovery through slow retries often fails.

The opening-threshold metric is biased in the model. With no contact the fingers keep closing while the hand keeps plunging, so the model's training "depth" (−6.5 cm below the top) disagrees with the recorded value (−2.4 cm). Paired target comparisons still show the right direction: the share of grasps more than 1.5 cm below the top rises from 0.50 (Δ=0) to 0.75 (Δ=3.7) and 0.85 (Δ=4.5), but the absolute numbers aren't trustworthy. The policy's decision to close happens before contact, so a better, contact-independent metric is the hand height at the commit step: the first step after 30 where the gripper command stays above 0.3 for 4 steps. I'll validate this metric in the model against recorded commit heights, paired per episode, for training and target with the original weights. Then I'll sweep Δ using commit depth below the carton top. The fix is supported if the commit depth with Δ ≈ 3.7 matches the training commit depth.

```python
def commit_idx(a7, start=30, thr=0.3, L=4):
    ok=a7>thr
    for t in range(start, len(a7)-L):
        if ok[t:t+L].all(): return t
    return -1
def commit_stats(d, eps, W, top, t0=30, N=150, model=True):
    out=[]
    for e in eps:
        o=d['obs'][e]; a=d['actions'][e]
        if model:
            Zr,GOr,Ar=rollout(W,o,a,t0,N,shift=1); k=commit_idx(np.r_[a[:t0,7],Ar[:,7]])
            out.append((k, Zr[k-t0]-o[t0,9]-top if k>=t0 else np.nan))
        else:
            k=commit_idx(a[:,7]); out.append((k, o[k,51]-o[t0,9]-top))
    return np.array(out)
ctr_rec=commit_stats(tr, range(0,100,4), None, 0.081, model=False)
ctr_mod=commit_stats(tr, range(0,100,4), W_orig, 0.081)
ctg_rec=commit_stats(tg, range(20), None, 0.0624, model=False)
ctg_mod=commit_stats(tg, range(20), W_orig, 0.0624)
for nm,r,m in [('TRAIN',ctr_rec,ctr_mod),('TARGET',ctg_rec,ctg_mod)]:
    dd=m[:,1]-r[:,1]
    print(nm,'recorded commit step med %.0f depth med %.4f | model step med %.0f depth med %.4f | paired depth err med %.4f MAD %.4f, step err med %.1f'%(np.median(r[:,0]),np.nanmedian(r[:,1]),np.median(m[:,0]),np.nanmedian(m[:,1]),np.nanmedian(dd),np.nanmedian(np.abs(dd)),np.median(m[:,0]-r[:,0])))
print('recorded TRAIN commit depth (all 100):', np.round(np.percentile(commit_stats(tr, range(100), None, 0.081, model=False)[:,1],[10,25,50,75,90]),4))
for Dl in [0.0, 0.030, 0.037, 0.045, 0.055]:
    Wd,_=build_edit(Dl, 0.0184 if Dl>0 else 0.0)
    m=commit_stats(tg, range(20), Wd, 0.0624)
    print('TARGET Delta %.3f model commit step med %.0f, depth pct10/25/50/75/90 %s'%(Dl, np.median(m[m[:,0]>0,0]), np.round(np.nanpercentile(m[:,1],[10,25,50,75,90]),4)))
```