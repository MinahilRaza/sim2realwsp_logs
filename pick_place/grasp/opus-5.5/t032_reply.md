HYPOTHESIS: The target gripper's command ramp is ~3.05x slower. In training the policy starts the final close ~6 steps before contact, at the height where it stops descending (~5.2 cm above the carton centre), and lifts when the fingers stop. In the target the fingers start wider (pre-shaping is slower) and need ~12+ steps, so the arm leaves before contact.

The aligned approach shows the hand is laterally centred (median offset 0.8-1.4 cm) from ~15 steps before contact and descends ~2.5 mm/step. It stops at ~5.2 cm above the carton centre exactly when the fingers contact. Starting the final close ~6 steps earlier (at ~7.8 cm above the centre, fingertips at the carton top) would therefore be geometrically safe, because the slow fingers stay wider than the carton for most of the descent. So "anticipate by closing earlier" is a real second lever, distinct from "wait longer" (fix A). To see how it could be implemented, I'll look at the a7 pre-activation (before the output clip) by phase and around the training final-close onset, plus an attribution of which inputs turn a7 positive. If a7 hovers just below zero (≈ -0.2 to -0.6) during the late descent but is strongly negative during release and back-off, a modest a7 bias shift would make it close earlier mainly at the grasp.

```python
z7_tr=preclip(W_orig,O_tr.reshape(-1,64))[:,7].reshape(100,500)
z7_tg=preclip(W_orig,O_tg.reshape(-1,64))[:,7].reshape(20,500)
labtr=phase_label(tr['phases']); labtg=phase_label(tg['phases'])
for nm,z7,lab in [('train',z7_tr,labtr),('target',z7_tg,labtg)]:
    for L,pn in enumerate(['pre','grasped','carry','placed']):
        m=lab==L; print(nm,pn,'z7 percentiles 5,25,50,75,95', np.percentile(z7[m],[5,25,50,75,95]).round(2))
# aligned on grasp onset in training
rows=[]
for e in range(100):
    g=tr['phase_first_step'][e,1]
    if g<30: continue
    for k in range(-25,4): rows.append((k,z7_tr[e,g+k]))
dz7=pd.DataFrame(rows,columns=['k','z7']); print(dz7.groupby('k').z7.describe()[['25%','50%','75%']].round(2).T.to_string())
# after release cmd in training (placed, hand hovering): z7
rows=[]
for _,r in rtr.iterrows():
    for k in range(0,60,5): rows.append((k,z7_tr[int(r.e),min(int(r.rel_cmd)+k,499)]))
print(pd.DataFrame(rows,columns=['k','z7']).groupby('k').z7.describe()[['25%','50%','75%']].round(2).T.to_string())
```