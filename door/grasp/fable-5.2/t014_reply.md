HYPOTHESIS: The target gripper has a much lower finger force limit (finger speed capped at 0.050 m/s); the policy starts opening the gripper so late that the fingers are often still partly closed when they reach the handle, and the weak finger 0 cannot finish opening against the contact, so the handle does not enter the gripper; a looser hold during the pull is a secondary effect.

The per-episode table supports this across both environments. All six training failures and target failure 5 have the handle first pushed at t=30-41 with finger 0 nearly closed (0.0005-0.02 m open), and target failure 14 has contact at t=49 with finger 0 at 0.029; training successes typically have finger 0 at 0.027-0.030 at first contact. Target episodes 7, 9 and 11 also touched the handle with closed fingers and recovered only slowly (episode 9 at t=497), so this is the dominant risk and it is the same weakness that causes the training failures, made worse by the weak gripper. Some of my automatic timing columns are noisy (the "inside" detector fires early), so I will not rely on them. Next I need to see how the policy decides the gripper command during the approach: I will print the sign pattern of a[7] over the first 70 steps for several episodes in both environments and tabulate first-contact finger opening against success, then move on to which inputs drive a[7] there.

```python
def pat(A, e, T=70):
    return ''.join('+' if a>0 else '-' for a in A[e,:T,7])
print('a7 sign pattern t=0..69 (+ close, - open)')
for e in [0,1,2,3,5,7,9,11,14,16]:
    print(f'train  ep{e:2d} s{int(tr["success"][e])}', pat(Ta,e))
    print(f'target ep{e:2d} s{int(tg["success"][e])}', pat(Ga,e))
for e in [34,49,56,78]:
    print(f'train  ep{e:2d} s{int(tr["success"][e])}', pat(Ta,e))

# success vs finger0 opening at first handle push
for name,cs in [('train',cs_tr),('target',cs_tg)]:
    for lo,hi in [(-1,0.01),(0.01,0.02),(0.02,0.03),(0.03,0.05)]:
        m = (cs.f0_handle>=lo)&(cs.f0_handle<hi)
        print(name, f'f0 at first handle push in [{lo},{hi}): n={m.sum():3d} success={cs.succ[m].mean() if m.sum() else float("nan"):.2f}  mean t_handle={cs.t_handle[m].mean() if m.sum() else float("nan"):.1f}')
# a7 value statistics in approach by time
for name,A in [('train',Ta),('target',Ga)]:
    print(name, 'mean a7 by t (0..60 step 4):', A[:,0:61:4,7].mean(0).round(2))
    print(name, 'frac a7<0 by t  (0..60 step 4):', (A[:,0:61:4,7]<0).mean(0).round(2))
```