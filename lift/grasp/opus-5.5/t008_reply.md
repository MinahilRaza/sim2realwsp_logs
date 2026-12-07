HYPOTHESIS: The held cube tilts and slides more in the target grip (larger tilt, wider finger width, larger eef-cube offset), consistent with a heavier cube and/or lower friction. Some target episodes also diverge long before grasp, which needs explanation.

The run had a bug: cube z already exceeds 0.83 at t=0 (the first observation probably comes before the cube settles), so "held" started at 0. The comparison still shows clear differences. Final tilt is larger in most target episodes (ep 1 16.6° vs 5.3°, ep 11 14.7° vs 3.6°, ep 19 13.0° vs 8.5°). Final finger width is larger in 17 of 20 target episodes, and the cube sits lower relative to the gripper. Next I will look at the early divergences in eps 6, 15 and 19 (t = 8, 11, 7), since an object property should not matter before contact. I will also look at the initial settle of the cube (t = 0-10). A difference in how the cube falls/settles on the table, or in early cube motion, would point to mass/friction of the cube. A first divergence in the arm or gripper would point elsewhere.

```python
for i in [6,15,19,3,0]:
    d = np.abs(Otr[i]-Otg[i])
    for thr in [1e-5,1e-4,1e-3,1e-2]:
        idx=np.where(d.max(1)>thr)[0]; t0=idx[0] if len(idx) else -1
        f = sorted([(k, d[t0, OBS_FIELDS[k]].max()) for k in fields], key=lambda z:-z[1])[:3] if t0>=0 else []
        print(i, thr, t0, [(k,f'{v:.1e}') for k,v in f])
print('cube z first steps ep6 train', Otr[6,:12,2].round(4)); print('cube z first steps ep6 target', Otg[6,:12,2].round(4))
print('a7 ep6 train', Atr[6,:15,7].round(2)); print('a7 ep6 target', Atg[6,:15,7].round(2))
print('grip w ep6 tr', (Otr[6,:15,56]-Otr[6,:15,57]).round(4)); print('grip w ep6 tg', (Otg[6,:15,56]-Otg[6,:15,57]).round(4))
```