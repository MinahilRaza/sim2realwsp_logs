HYPOTHESIS: in the target the hand slips relative to the handle during the pull (hand travels 0.457 m per rad of hinge rotation vs 0.412 in training), consistent with lower friction between the gripper and the handle (or a more compliant handle), so pulls with a loosely open gripper fail to carry the door.

The pull-phase "gear ratio" (hand travel per radian of door opening) is larger in the target (mean 0.457, up to 0.55) than in training (0.412±0.024, max 0.467), i.e. the hand moves further than the door — slip. I'll print the full training table of turn-phase quantities to see if slip also appears during turning (hand travel per radian of handle angle) and check how the per-episode slip relates to the finger opening and the hand's y offset, in both environments: if slip correlates with fingers being open and off-centre, the mechanism is a lost hook rather than friction per se.

```python
pd.set_option('display.width',200)
print(P1[['turn_steps','hand_per_rad_turn','handz_per_rad','pull_steps','hand_per_rad_pull']].describe().loc[['mean','std','min','max']].round(3))
# correlate slip during pull with finger opening and y offset during pull
def pull_feats(O):
    rows=[]
    for e in range(O.shape[0]):
        hz=O[e,:,6]
        if (hz>0.3).any():
            t1=int(np.argmax(hz>0.05)); t2=int(np.argmax(hz>0.3))
            rows.append((e,O[e,t1:t2,60].mean(),O[e,t1:t2,11].mean(),O[e,t1:t2,10].mean(),O[e,t1:t2,12].mean()))
        else: rows.append((e,np.nan,np.nan,np.nan,np.nan))
    return pd.DataFrame(rows,columns=['ep','g_pull','dy_pull','dx_pull','dz_pull'])
F1=P1.merge(pull_feats(tr['obs']),on='ep'); F2=P2.merge(pull_feats(tg['obs']),on='ep')
print("train corr slip~g: %.2f slip~dy: %.2f"%(F1[['hand_per_rad_pull','g_pull']].corr().iloc[0,1],F1[['hand_per_rad_pull','dy_pull']].corr().iloc[0,1]))
print("target corr slip~g: %.2f slip~dy: %.2f"%(F2[['hand_per_rad_pull','g_pull']].corr().iloc[0,1],F2[['hand_per_rad_pull','dy_pull']].corr().iloc[0,1]))
print("train g_pull mean %.4f dy %.4f dx %.4f dz %.4f"%tuple(F1[['g_pull','dy_pull','dx_pull','dz_pull']].mean()))
print("target g_pull mean %.4f dy %.4f dx %.4f dz %.4f"%tuple(F2[['g_pull','dy_pull','dx_pull','dz_pull']].mean()))
print(F2[['ep','hand_per_rad_pull','g_pull','dy_pull','dx_pull','dz_pull']].round(3).to_string())
```