HYPOTHESIS: The delay makes the lateral joint loops oscillate slowly. The oscillation drives a7 into long "open" runs which drop the cube. The saved edit lowers the lateral loop gain (and the in-plane gain a little), which should remove the slow mode; the remaining assumption to verify is the 5-step length that I used as the "run long enough to open".

The saved edit is verified: only W2/b2 rows 0–6 changed (lateral ×0.25, in-plane ×0.8, row 7 ×1), all other tensors are untouched, the saved forward pass equals the predicted one exactly (max diff 0.0), and a7 is unchanged on 50,000 train and 10,000 target observations. I must correct one sentence from my last message: I wrote "about 16 pairs", but counting properly I scored 14 distinct (g_lat, g_inp) pairs plus lead and derivative-scale variants, around 30 settings in total. The choice was mine from the tables (an informed selection, not a blind one). One thing I used without checking is the threshold "a7<0 run ≥5 steps": it rests on my memory of the gripper integrator (0.2 per step, saturated at 1). I now test it on the recorded data: for a7<0 runs of length L started while the fingers are closed (fw<0.05), how does the finger width change in the following 10 steps, separately for train and target? If widths only grow for runs of 5 or more, the threshold is right; if shorter runs already open the gripper, the statement "15/18 drops are preceded by long runs" understates the effect but does not change the mechanism, and I will state the finding accurately.

```python
def open_effect(O,A,lag,nm):
    res={}
    n=len(O)
    for e in range(n):
        fw_=O[e,:,56]-O[e,:,57]; a7=A[e,:,7]; t=60
        while t<480:
            if a7[t]<0 and a7[t-1]>=0 and fw_[t]<0.05 and fw_[t]>0.015:
                L=1
                while t+L<490 and a7[t+L]<0: L+=1
                if t+L+lag+10<500:
                    dmax=fw_[t:t+L+lag+10].max()-fw_[t]
                    res.setdefault(min(L,10),[]).append(dmax)
                t+=L
            else: t+=1
    print(nm,'(L = length of consecutive a7<0, value = max fw growth [m] in the next steps; fingers closed at start)')
    for L in sorted(res): print('   L=%2d n=%3d  median %.4f  max %.4f  frac growing >0.004: %.2f'%(L,len(res[L]),np.median(res[L]),max(res[L]),np.mean(np.array(res[L])>0.004)))
open_effect(OTa,ATa,0,'train'); open_effect(OGa,AGa,3,'target')
```