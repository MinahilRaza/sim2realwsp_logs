HYPOTHESIS: the handle in the target is physically different (geometry or friction), so the gripper cannot seat on it as in training: the eef stays ~3.5 cm from the handle site, the arm gets blocked, the gripper command dithers around zero and the handle is never fully turned

In target ep 5 the arm is physically blocked (joint commands saturate at +1 on joint 3 yet the eef does not move for 100 steps), the eef sits 2 cm behind, 2 cm beside and 1.7 cm below the handle site, and the gripper action dithers so the fingers stay at 0.019; in the training twin the eef reaches the handle (dist 0.015), closes to 0.036 and turns the handle by moving down. I will now compare, across all episodes, where the eef sits relative to the handle while the handle is being turned (handle angle 0.3–1.3) and the finger opening during that phase, plus the ratio of handle rotation to eef descent (effective lever radius). Systematic offsets in the target would reveal a changed handle size/shape; a different lever radius would reveal a changed handle length.

```python
def turn_stats(obs):
    rows=[]
    for e in range(obs.shape[0]):
        o=obs[e]; hq=o[:,13]
        m=(hq>0.3)&(hq<1.3)
        if m.sum()<5: rows.append([np.nan]*7); continue
        rel=o[m,10:13]; 
        # lever radius: fit dz vs dtheta
        idx=np.where(m)[0]; dz=o[idx[-1],51]-o[idx[0],51]; dth=hq[idx[-1]]-hq[idx[0]]
        rows.append([rel[:,0].mean(), rel[:,1].mean(), rel[:,2].mean(), np.linalg.norm(rel,axis=1).mean(), o[m,60].mean(), -dz/dth, m.sum()])
    return pd.DataFrame(rows, columns=['hx','hy','hz','dist','grip','radius','n'])
s1=turn_stats(tr['obs'][:20]); s2=turn_stats(tg['obs'])
print(pd.concat([s1.add_suffix('_tr'), s2.add_suffix('_tg')],axis=1)[['dist_tr','dist_tg','hx_tr','hx_tg','hy_tr','hy_tg','hz_tr','hz_tg','grip_tr','grip_tg','radius_tr','radius_tg','n_tr','n_tg']].round(3).to_string())
print(turn_stats(tr['obs'])[['dist','hx','hy','hz','grip','radius']].describe().round(3))
```