HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor), and the policy's clamp height, learned on the 16.2 cm carton, is too near the top of the shorter carton. Target episodes succeed only when the policy happens to delay its close command and keeps descending.

The matched-seed table is decisive about the mechanism. In every target success with a low clamp (seeds 0, 2, 7, 8, 10), the policy delayed its close command by 9-16 steps relative to the training twin, and the hand kept descending to z ≈ 0.89 instead of 0.93. In the target-specific failures (1, 35, 15, 25, 37) it closed at nearly the same step and absolute height as in training (0.91-0.93), too close to the shorter carton's top. So the close decision only partly accounts for the carton's height. Now I'll test how the close command (a[7]) and the vertical motion depend on the perceived relative height near the decision point. Using observations at the recorded close step and 5 steps before it, in both environments, I'll sweep a world-z shift δ of the perceived carton (relative and absolute together, and each alone) and read a[7] and the intended dz. If a[7] at the close step turns negative for δ ≈ -0.02 while the intended motion is still downward, a perceived-carton offset would delay closing and let the hand descend about 2 cm more, as needed.

```python
def sweep_at_close(ob, ac, eps_close, offs=(-5,0), deltas=(-0.04,-0.03,-0.019,-0.01,0,0.01,0.019), which='both'):
    res = {}
    for off in offs:
        X = np.stack([ob[e, t+off] for e,t in eps_close if t>=0])
        row=[]
        for d in deltas:
            a1,dp1 = intended(shift_carton(X,d,which))
            row.append((np.round(np.median(a1[:,7]),2), np.round((a1[:,7]>0).mean(),2), np.round(1000*np.median(dp1[:,2]),1)))
        res[off]=row
    return res
deltas=(-0.04,-0.03,-0.019,-0.01,0,0.01,0.019)
ec_tr = [(e, close_event(atr[e])) for e in range(100)]
ec_tg = [(i, close_event(atg[i])) for i in range(20)]
for which in ['both','rel','abs']:
    for name,ob,ac,ec in [('train',otr,atr,ec_tr),('target',otg,atg,ec_tg)]:
        r = sweep_at_close(ob,ac,ec,which=which)
        for off,row in r.items():
            print(which,name,'off',off,' '.join(f'{d:+.3f}:{x}' for d,x in zip(deltas,row)))
```