HYPOTHESIS: The target gripper's command ramp is ~3.05x slower. The policy starts the carry at the same step as in training, when the target fingers are still 0.05-0.07 m apart instead of at contact (~0.045 m), because its timing (close command → descend while the fingers move → carry when they stop) is calibrated to a fast gripper.

The classification shows carry onset in the target within a few steps of training in nearly every episode (e.g. seed 0: 79 vs 78; seed 9: 71 vs 74). Width at carry is 0.05-0.07 m in the target versus mostly 0.04-0.055 in training, so the arm needs to wait about 5-10 steps longer, or the close command must come that much earlier. Stalls with a7 dithering occur in both environments (e.g. seed 12/14/22 in training too), so dithering is not target-specific. To judge the "anticipate: close earlier" option against "wait longer" (fix A), I need the approach geometry: where the grip site is relative to the carton (gripper frame, height above its centre) and how fast it approaches, in the 15 steps before and 10 after the training close onset. If the hand is still several cm above the carton top 10 steps before closing, closing earlier would miss the carton, and waiting is the better lever.

```python
rows=[]
for e in range(100):
    on=otr_[e]
    if on<20: continue
    for k in range(-15,11,1):
        t=on+k; o=O_tr[e,t]
        rows.append((k, o[0],o[1],o[2], o[51]-o[9], np.linalg.norm(o[7:9]-o[49:51]), W_tr[e,t], IX_tr[e,t,2]*1000, (O_tr[e,t+1,51]-o[51])*1000))
dfa=pd.DataFrame(rows,columns=['k','m2e_x','m2e_y','m2e_z','eef_above_milk','xy_dist','w','dz_int','dz_actual'])
print(dfa.groupby('k').median().round(3).to_string())
```