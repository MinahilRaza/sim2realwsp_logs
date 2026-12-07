The handle starts turning on the same schedule in both environments (h>0.5 at t≈90). But in the target it stalls at about 0.75-1.07 rad around t≈150-165, whereas in training it continues to 1.4-1.57. The hinge stays near 0.02 in the target, so the latch is never fully released. The training hinge starts moving only once the handle passes about 1.1 rad. That fits a handle that resists more as it is turned (stiffer spring or more friction), with the policy's push force unable to overcome it. I'll check how the policy acts during this stall: whether its actions are saturated, how the handle velocity falls with angle in each environment, and what the arm does during the push.

```python
def handle_vel_by_angle(O, eps, tag):
    h=O[eps,:,13]; dh=np.diff(h,axis=1); hh=h[:,:-1]
    bins=[0.1,0.3,0.5,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4]
    out=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        m=(hh>=lo)&(hh<hi)&(np.arange(499)[None,:]<250)
        out.append((lo,hi,m.sum(),dh[m].mean() if m.sum() else np.nan))
    print(tag, [(f'{a:.1f}-{b:.1f}',n,round(v,4)) for a,b,n,v in out])
handle_vel_by_angle(O_tr, [e for e in range(100) if tr['success'][e]], 'TRAIN dh/step')
handle_vel_by_angle(O_tg, list(range(20)), 'TARGET dh/step')
# actions during stall phase (t 130-200) for target; compare to train in the same time window
def act_stats(A, O, eps, t0, t1):
    a=A[eps,t0:t1,:7]
    return np.abs(a).mean(), (np.abs(a)>0.95).mean(), a.mean((0,1))
print('train t130-200', act_stats(A_tr,O_tr,[e for e in range(100) if tr['success'][e]],130,200))
print('target t130-200', act_stats(A_tg,O_tg,list(range(20)),130,200))
# in target, time-resolved mean action over joints for t=100..200 step 10
for t in range(90,210,10):
    print(t, 'TR', A_tr[:20,t:t+10,:].mean((0,1)).round(2), ' TG', A_tg[:,t:t+10,:].mean((0,1)).round(2))
```