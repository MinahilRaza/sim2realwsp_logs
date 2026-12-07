HYPOTHESIS: in both environments the fingers are blocked by the handle during contact, but in the target they stall fully open (0.040) while in training they close partially around the lever (0.015–0.037); so either the lever sits differently between the fingers (hand offset) or the target gripper lacks the force to close on the lever — the two fingers' asymmetry should tell which.

Close commands near the handle produce almost no finger motion in either environment (Δg ≈ −0.0001/step in training at 0.02–0.04, ≈0 in the target at 0.040), so contact blocking exists in both; the difference is where the fingers stall. I'll compare the two fingers separately (finger 1 = obs[60], finger 2 = −obs[61]) during the turn and pull phases: if the lever is off-centre between the fingers one finger would stall early and the other run to the limit, so a train–target difference in asymmetry would point to hand placement, whereas symmetric stalling at the limit in the target points to the fingers not closing at all.

```python
def finger_asym(O,label):
    rows=[]
    for e in range(O.shape[0]):
        hq=O[e,:,13]; hz=O[e,:,6]
        for name,m in [('turn',(np.abs(hq)>0.3)&(np.abs(hq)<1.3)),('pull',(hz>0.05)&(hz<0.3)),('open',hz>0.3)]:
            if m.sum()>3:
                rows.append((label,e,name,O[e,m,60].mean(),-O[e,m,61].mean(),(O[e,m,60]+O[e,m,61]).mean()))
    return pd.DataFrame(rows,columns=['env','ep','phase','f1','f2','f1_minus_f2'])
FA=pd.concat([finger_asym(tr['obs'],'train'),finger_asym(tg['obs'],'target')])
print(FA.groupby(['env','phase'])[['f1','f2','f1_minus_f2']].agg(['mean','std']).round(4))
print(FA[(FA.env=='target')].pivot(index='ep',columns='phase',values=['f1','f2']).round(4).to_string())
```