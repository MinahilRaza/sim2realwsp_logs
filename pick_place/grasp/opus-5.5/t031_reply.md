HYPOTHESIS: The target gripper's command ramp is ~3.05x slower. The policy coordinates arm and gripper by timing: the final close starts ~6 steps before contact, the arm lifts and carries when the fingers stop, and its phase transitions are self-sustained through joint velocity. With 3x slower fingers the carry starts before contact.

Arm outputs are saturated most of the time (median pre-clip |z| 1-5 in all phases), so scaling output rows cannot slow the arm; "act less strongly with the arm" is not a viable lever. The carry switch at grasp is again carried mostly by the arm's own joint velocity (-12.8 of the +23 mm/step change), with gripper inputs contributing ±2-3. That leaves two levers: make the policy wait longer through its finger-velocity reading (fix A), and/or make it close earlier (anticipation). To judge the second, I'll align training episodes on grasp onset and look at the 25 steps before contact: a7, width, height above the carton centre, horizontal offset, and hand speed. If ~18-20 steps before contact the hand is already laterally centred over the carton and only descending, closing earlier is geometrically safe.

```python
rows=[]
for e in range(100):
    g=tr['phase_first_step'][e,1]
    if g<30: continue
    for k in range(-25,4):
        t=g+k; o=O_tr[e,t]
        rows.append((k,A_tr[e,t,7],W_tr[e,t],o[51]-o[9],np.linalg.norm(o[7:9]-o[49:51]),np.linalg.norm(O_tr[e,t+1,49:52]-o[49:52])*1000, o[0],o[1],o[2]))
dfp=pd.DataFrame(rows,columns=['k','a7','w','eef_above','xy_off','speed_mm','m2e_x','m2e_y','m2e_z'])
print('n eps', dfp.k.value_counts().iloc[0])
print(dfp.groupby('k').median().round(3).to_string())
print('p90 xy_off by k', dfp.groupby('k').xy_off.quantile(0.9).round(3).values)
```