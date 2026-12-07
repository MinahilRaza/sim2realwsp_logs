HYPOTHESIS: the target environment corrupts the pot-position observation. All pot-derived fields (pot_pos, handle positions, gripper-to-handle vectors) are shifted by about +1 cm in x plus a few mm of noise in all axes, while the robot state is exact.

At step 0 every target episode has the same rigid shift on pot_pos and both handles: x is +0.5 to +1.6 cm (mean about +1.0 cm), and y and z have ±0.5 to 0.8 cm of noise. The target pot z goes as low as 0.862, which would put the pot bottom 8 mm inside the table. So this is very likely an observation error, not a real displacement. The pot quaternion is unaffected. I need to know whether this is a constant per-episode bias, per-step noise, or a drift. I will look at the pot_pos time series in the first 15 steps, while the pot rests untouched. In training it should be perfectly constant. If the target shows step-to-step jitter, it is per-step noise; if it is constant, it is a per-episode offset.

```python
np.set_printoptions(suppress=True, linewidth=180)
for k in [0,5,7,18]:
    s=seeds[k]
    print('seed',s,'target pot_pos steps0-12 minus train step0 pos')
    print(np.round(f(O_tg[k,:13],'pot_pos')-f(O_tr[s,0],'pot_pos'),4).T)
    print('train jitter', np.round(np.abs(np.diff(f(O_tr[s,:13],'pot_pos'),axis=0)).max(),6))
# step-to-step diffs in target at rest (first 12 steps)
dd = np.diff(f(O_tg[:,:13],'pot_pos'),axis=1)
print('target step diff std per axis', np.round(dd.reshape(-1,3).std(0),5))
```