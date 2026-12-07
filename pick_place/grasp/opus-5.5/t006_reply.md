HYPOTHESIS: The target gripper's command ramp is roughly 2-3x slower: the per-step finger change is constant and independent of |a7|. Fingers therefore take several times longer to close on the carton, while the policy's arm motion follows its training-time timing and pulls away before contact.

In the target the width changes by a tight ~0.0023 m/step (p10-p90 0.0015-0.0025) regardless of command magnitude. That fits a sign-based, rate-limited command ramp that is slower than in training, not a gain change. The training mid-stroke statistic is sparse because training strokes finish quickly. To quantify the slowdown in grasp-relevant terms, I'll align episodes on the onset of the close command near the grasp. I'll compare the mean width profile and the number of steps until the width reaches carton width (~0.05 m) or the grasp flag turns on. The aim is a number like "contact after k steps in training versus K steps in the target", plus a check of how far the arm has moved by then.

```python
def close_profiles(O, A, P, n=25):
    prof=[]; onsets=[]; gsteps=[]; eefmove=[]
    for e in range(O.shape[0]):
        a=A[e,:,7]
        # first close onset: a7>0.0 after step 30, where previous 5 steps were negative
        on=None
        for t in range(35,400):
            if a[t]>0 and (a[t-5:t]<0).all():
                on=t;break
        if on is None: continue
        w=O[e,on:on+n+1,60]-O[e,on:on+n+1,61]
        prof.append(w); onsets.append(on)
        g=np.where(P[e,on:on+n,1])[0]
        gsteps.append(g[0] if len(g) else -1)
        eefmove.append(np.linalg.norm(O[e,on:on+n+1,49:52]-O[e,on,49:52],axis=1))
    return np.array(prof), np.array(onsets), np.array(gsteps), np.array(eefmove)
ptr, otr_, gtr, mtr = close_profiles(O_tr,A_tr,tr['phases'])
ptg, otg_, gtg, mtg = close_profiles(O_tg,A_tg,tg['phases'])
print('train n',len(ptr),'mean width after onset:',ptr.mean(0)[:16].round(4))
print('target n',len(ptg),'mean width after onset:',ptg.mean(0)[:26].round(4))
print('train steps to grasp after onset:', np.percentile(gtr[gtr>=0],[10,50,90]), 'frac no grasp in 25:', (gtr<0).mean())
print('target steps to grasp after onset:', gtg, )
print('train eef displacement (m) after onset at k=0..15:', np.median(mtr,0)[:16].round(3))
print('target eef displacement:', np.median(mtg,0)[:26].round(3))
print('target onsets', otg_, 'train onsets matched', otr_[:20])
```