HYPOTHESIS: the policy's bang-bang velocity dither (joints 0/2/4/5/6) becomes a slow large oscillation in the half-gain target plant, and since a[7] is contaminated by those velocities the sign-integrating gripper receives runs of premature close votes during descent (early edge grasps) and runs of open votes during the hold (loosening grip), which together produce the late lifts, low hangs and drops.

Zeroing the perceived joint-2 velocity reduces premature close votes in the target by ~a third in the open-loop check, and in the hold phase removing the dither velocities would raise the share of close votes from 0.78 to 0.99 in the target (0.80→0.85 in training), supporting the contamination picture; the modest open-loop size is expected because the dither itself would change in closed loop once the velocity feedback is altered. Before designing the edit I want to see the hold-phase dynamics directly (time course of actions, velocities and finger positions in a target vs training hold), to confirm the slow oscillation and the intermittent open votes, and to check which joints dither in the hold.

```python
def course2(d,i,t0,t1):
    o=d['obs'][i]; a=d['actions'][i]
    print(' t   a0..a6                                  a7     jv0..jv6                                   grip   cz    eefz')
    for t in range(t0,t1):
        print('%3d'%t, a[t,:7].round(2), '%5.2f'%a[t,7], o[t,31:38].round(3), o[t,56].round(3), o[t,2].round(3), o[t,47].round(3))
print('TRAIN ep0 hold'); course2(tr,0,220,240)
print('TARGET ep0 hold'); course2(tg,0,220,244)
# dither period estimate: autocorrelation of a2 sign in hold phase
def period(d,i,t0=200,t1=480):
    s=np.sign(d['actions'][i,t0:t1,2]); 
    flips=np.sum(s[1:]!=s[:-1]); return 2*(t1-t0)/max(flips,1)
print('a2 dither period hold: train', np.round([period(tr,i) for i in range(10)],1), 'target', np.round([period(tg,i) for i in range(10)],1))
print('a2 dither period descent: train', np.round([period(tr,i,30,80) for i in range(10)],1), 'target', np.round([period(tg,i,30,100) for i in range(10)],1))
```