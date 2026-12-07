HYPOTHESIS: the target door's dynamic parameters (hinge or handle friction/damping/spring, door mass) differ while all geometry is identical; this slows the turn/pull and makes the open-fingered hooking lose the handle.

The handle geometry (handle_pos − door_pos as a function of handle angle) and initial door poses are identical in the two environments, so the change is purely dynamic. I'll now compare the speed of the two contact phases across all episodes: the time to turn the handle from 0.3 to 1.3 rad and the hand's vertical travel per radian (slip along the lever), and the time to swing the door from 0.05 to 0.30 rad together with the hand's travel per radian of hinge motion. Slower phases with the same hand travel would indicate more resistance; larger hand travel per radian indicates slip.

```python
def phase_speed(O):
    rows=[]
    for e in range(O.shape[0]):
        hq=O[e,:,13]; hz=O[e,:,6]; eef=O[e,:,49:52]
        r=[e]
        if (hq>1.3).any() and (hq>0.3).any():
            t1=int(np.argmax(hq>0.3)); t2=int(np.argmax(hq>1.3))
            r+= [t2-t1, np.linalg.norm(eef[t2]-eef[t1])/(hq[t2]-hq[t1]), (eef[t2,2]-eef[t1,2])/(hq[t2]-hq[t1])]
        else: r+=[np.nan]*3
        if (hz>0.3).any():
            t1=int(np.argmax(hz>0.05)); t2=int(np.argmax(hz>0.3))
            r+= [t2-t1, np.linalg.norm(eef[t2]-eef[t1])/(hz[t2]-hz[t1])]
        else: r+=[np.nan]*2
        rows.append(r)
    return pd.DataFrame(rows,columns=['ep','turn_steps','hand_per_rad_turn','handz_per_rad','pull_steps','hand_per_rad_pull'])
P1=phase_speed(tr['obs']); P2=phase_speed(tg['obs'])
print("TRAIN\n",P1.describe().loc[['mean','std','min','max']].round(3))
print("TARGET\n",P2.describe().loc[['mean','std','min','max']].round(3))
print(P2.round(3).to_string())
```