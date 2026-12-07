HYPOTHESIS: the target has lower finger–handle friction (or a weaker grasp) so under pull load the eef slides sideways along the handle until finger 1 is pushed to its limit (0.0403) and the pinch is lost; the policy, whose gripper command dithers around zero, never re-establishes a firm pinch

The two finger joints move independently: in the training open phase they sit at (0.028, −0.004), i.e. the handle is pinched off-centre; in the target they end at (0.0403, −0.0005), i.e. finger 1 at its hard limit and finger 2 fully closed, meaning the handle has displaced the eef sideways by ~1.5–2 cm (handle_to_eef y goes −0.005→−0.020 in ep 4) and the pinch is gone. I will now tabulate both finger joints and the handle offset in each phase for all episodes of both environments, and examine the slip event timing relative to the policy's gripper and arm commands, to confirm the loss of pinch is systematic in the target and absent in training.

```python
def phase_table(data,E):
    rows=[]
    for e in range(E):
        o=data['obs'][e]; a=data['actions'][e]; hq=o[:,13]; hinge=o[:,6]
        turn=(hq>0.3)&(hq<1.3); pull=(hq>=1.5)&(hinge<0.3); opn=hinge>=0.3
        r={}
        for nm,m in [('turn',turn),('pull',pull),('open',opn)]:
            if m.sum()<3: r[nm+'_q0']=np.nan; r[nm+'_q1']=np.nan; r[nm+'_hy']=np.nan; r[nm+'_a7']=np.nan; continue
            r[nm+'_q0']=o[m,60].mean(); r[nm+'_q1']=o[m,61].mean(); r[nm+'_hy']=o[m,11].mean(); r[nm+'_a7']=a[m,7].mean()
        rows.append(r)
    return pd.DataFrame(rows)
T1=phase_table(tr,100); T2=phase_table(tg,20)
print('TRAIN (100) means/std'); print(T1.describe().loc[['mean','std','min','max']].round(4).to_string())
print('TARGET (20)'); print(T2.describe().loc[['mean','std','min','max']].round(4).to_string())
print('fraction of episodes with open_q0>0.039: train', (T1.open_q0>0.039).mean(), 'target', (T2.open_q0>0.039).mean())
```