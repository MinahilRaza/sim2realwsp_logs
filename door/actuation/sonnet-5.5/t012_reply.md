HYPOTHESIS: the target has a 2-step action delay and a weaker arm (effective gain about 0.5-0.8x, i.e. kp roughly halved or a smaller action scale), so the policy cannot push the handle past about 1.1 rad.

Delay 2 is clearly the best (error 0.37 against 0.59 for delay 0 and 0.50 for delay 3 at kp=30). Gain is degenerate with scale along a valley: kp≈25 with scale 1 fits as well as the training baseline, and (kp 35, scale 0.8) is nearly as good. The stall at handle ≈1.09 looks like a force balance: while pushing on the blocked handle, the arm force scales with kp·0.05·a, so lower kp or scale means a weaker push against the handle's return spring. To check this, I'll look at what the policy outputs while stalled in the target (are the arm commands saturated or near zero?) and compare with the training policy's commands at the same handle angle.

```python
np.set_printoptions(linewidth=220, suppress=True, precision=2)
# stall analysis: target failure episodes, steps 300-500
fail_tg=[e for e in range(20) if not tg['success'][e]]
print('target fail eps', fail_tg)
for e in fail_tg:
    seg=A_tg[e,300:500,:7]
    print(e, 'handle', round(O_tg[e,400,13],2), 'mean a', seg.mean(0), 'mean|a|', np.abs(seg).mean(0).round(2), 'std a', seg.std(0).round(2), 'q-drift', np.abs(q_tg[e,499]-q_tg[e,300]).max().round(3))
# training episodes: actions near handle 1.0-1.1 during turning phase (success eps)
sel=[]
for e in range(20):
    if tr['success'][e]:
        idx=np.where((O_tr[e,:,13]>0.95)&(O_tr[e,:,13]<1.15))[0]
        if len(idx): sel.append(A_tr[e,idx,:7].mean(0))
print('train mean a while handle in [0.95,1.15]:', np.mean(sel,0))
# how do target success eps go: mean a in same handle range
sel=[]
for e in range(20):
    if tg['success'][e]:
        idx=np.where((O_tg[e,:,13]>0.95)&(O_tg[e,:,13]<1.15))[0]
        if len(idx): sel.append(A_tg[e,idx,:7].mean(0))
print('target-success mean a while handle in [0.95,1.15]:', np.mean(sel,0))
# handle angle velocity during turning phase: train vs target (successes)
def handle_rate(O, eps):
    r=[]
    for e in eps:
        h=O[e,:,13]; idx=np.where((h>0.2)&(h<1.0))[0]
        if len(idx)>5: r.append((h[idx[-1]]-h[idx[0]])/(idx[-1]-idx[0]))
    return np.array(r)
print('handle rate rad/step  train', handle_rate(O_tr,[e for e in range(20) if tr['success'][e]]).mean(), ' target (all eps reaching>1.0)', handle_rate(O_tg,[e for e in range(20) if O_tg[e,:,13].max()>1.0]).mean())
```