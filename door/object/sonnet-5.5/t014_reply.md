HYPOTHESIS: The target handle resists turning more strongly (stiffer return spring or more friction), so the policy's push stalls at about 0.9-1.0 rad and the latch never fully releases.

Run 7 showed that the handle starts turning on the same schedule in both environments (h>0.5 at t≈90). In the target it peaks at about 0.75-1.07 rad at t≈150-165, while in training it goes on to 1.4-1.57 and the door opens. In the target the hinge stays near 0.02. I'll now check handle velocity against handle angle in each environment. I'll also check whether the policy's actions in the stall phase are saturated or relaxed, which decides whether I need to change how strongly the policy acts or what it perceives.

```python
def handle_vel_by_angle(O, eps, tag):
    h=O[eps,:,13]; dh=np.diff(h,axis=1); hh=h[:,:-1]
    bins=[0.1,0.3,0.5,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4]
    out=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        m=(hh>=lo)&(hh<hi)&(np.arange(499)[None,:]<250)
        out.append((lo,hi,m.sum(),dh[m].mean() if m.sum() else np.nan))
    print(tag, [(f'{a:.1f}-{b:.1f}',n,round(v,4)) for a,b,n,v in out])
succ_tr=[e for e in range(100) if tr['success'][e]]
handle_vel_by_angle(O_tr, succ_tr, 'TRAIN dh/step')
handle_vel_by_angle(O_tg, list(range(20)), 'TARGET dh/step')
def act_stats(A, eps, t0, t1):
    a=A[eps,t0:t1,:7]
    return np.abs(a).mean().round(3), (np.abs(a)>0.95).mean().round(3), a.mean((0,1)).round(2)
print('train t130-200', act_stats(A_tr,succ_tr,130,200))
print('target t130-200', act_stats(A_tg,list(range(20)),130,200))
for t in range(90,210,10):
    print(t, 'TR', A_tr[:20,t:t+10,:].mean((0,1)).round(2), ' TG', A_tg[:,t:t+10,:].mean((0,1)).round(2))
```