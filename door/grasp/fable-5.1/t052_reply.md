HYPOTHESIS: the target handle/hand contact geometry differs (fingers end up blocked at a 0.034–0.040 opening instead of ~0.022, and the hand sits further from the handle), suggesting a geometrically different handle (thicker/longer) or different handle friction in the target.

Both environments show the same pattern of a long close-command streak with the fingers barely moving — in training they stall at ~0.022 (fingers wrapped around the handle), in the target they stall at ~0.034–0.040 — so the fingers are blocked at a wider opening in the target, which suggests a thicker handle, or the fingers straddle something else. I'll now look at the hand's position relative to the handle in the two environments during the turn and pull phases (the three components of handle_to_eef_pos, in the door frame if possible), the eef orientation, and finger opening, to see where the hand is relative to the lever and whether the difference is consistent across target episodes (geometric cause) or variable (chaotic).

```python
def rel_stats(O,label):
    rows=[]
    for e in range(O.shape[0]):
        hq=O[e,:,13]; hz=O[e,:,6]
        turning=(np.abs(hq)>0.3)&(np.abs(hq)<1.3)
        pulling=(hz>0.05)&(hz<0.3)
        for name,m in [('turn',turning),('pull',pulling)]:
            if m.sum()>3:
                r=O[e,m,10:13].mean(0); g=O[e,m,60].mean()
                rows.append((label,e,name,r[0],r[1],r[2],np.linalg.norm(O[e,m,10:13],axis=1).mean(),g,O[e,m,52],))
    return rows
rows=rel_stats(tr['obs'],'train')+rel_stats(tg['obs'],'target')
D=pd.DataFrame([(a,b,c,d,e,f,g,h) for a,b,c,d,e,f,g,h,_ in rows],columns=['env','ep','phase','dx','dy','dz','dist','g'])
print(D.groupby(['env','phase'])[['dx','dy','dz','dist','g']].agg(['mean','std']).round(4))
# door rotation per episode (from door_pos & handle_pos) -> yaw of door frame
def door_yaw(o):
    v=o[3:6]-o[0:3]; return np.arctan2(v[1],v[0])
print("target per-episode turn-phase rel pos:")
print(D[(D.env=='target')&(D.phase=='turn')].round(4).to_string())
```