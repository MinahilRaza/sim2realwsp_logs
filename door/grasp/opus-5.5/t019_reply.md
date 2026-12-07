HYPOTHESIS: The target gripper's fingers are weak and slow (force-limited, about 0.05 m/s). The policy starts opening only when the handle is already near finger 1's sweep, so the weak finger 1 hits the handle and stays blocked. The policy has no learned response to a blocked finger and holds the jammed pose. The same weakness also loosens the hold while pulling.

The switch from closing to opening is spread across many layer-1 units: the largest single contribution (unit 162) is only 0.10 of a 0.63 total shift. Before-versus-after comparisons also mix cause and effect, because once the fingers move, the gripper-velocity feedback changes too. A single-unit "open earlier" edit therefore isn't obvious. Before designing the edit, I want to know whether the training-environment failures without finger lag (training episodes 34, 49, 78) are the same hover attractor in another form. I'll trace their gripper-frame handle offset, fingers and a7 through the approach. If they also hover with the handle about 3 cm to the side and a finger pressed on it, the failures in both environments share one cause: the opening finger fights the handle. A fix that keeps finger 1 out of the handle's way should then help both environments.

```python
def trace_local(Ob,Ac,i,steps):
    for t in steps:
        l,_=to_local(Ob,i,t)
        print(f'   t{t:3d} loc[{l[0]:+.3f},{l[1]:+.3f},{l[2]:+.3f}] g{Ob[i,t,60]:.3f},{Ob[i,t,61]:+.3f} a7{Ac[i,t,7]:+.2f} hq{Ob[i,t,13]:+.2f} |a|{np.abs(Ac[i,t,:7]).mean():.2f}')
for i in [34,49,78]:
    print('train ep',i); trace_local(O,A,i,range(26,130,8))
```