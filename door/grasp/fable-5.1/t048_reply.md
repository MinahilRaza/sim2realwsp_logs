HYPOTHESIS: the environment change is in the door assembly's contact dynamics (handle/door resistance or restoring forces); the pre-contact divergence is only chaotic amplification of 1e-4 numerical differences through the policy's high sensitivity to joint_vel/joint_acc inputs.

Before contact the normalised observation differences are dominated by joint_acc/joint_vel noise amplified by the policy (0.07 action difference at step 20 from a 1e-4 acceleration difference), so matched comparison is informative only statistically. The clearer signal is in the contact phases: in target ep 1 the door, once opened to 0.30, drifted back to 0.27 and the handle relaxed from 1.57 to 1.46 over 225 steps. I'll now characterise door and handle "holding" behaviour across all episodes of both environments: hinge drift after the maximum opening, handle relaxation after full turn, and the hand's distance/gripper state in that phase, to see whether the target door tends to swing back and whether the hand tends to lose the handle.

```python
def hold_stats(O):
    rows=[]
    for e in range(O.shape[0]):
        hz=O[e,:,6]; hq=O[e,:,13]; d=np.linalg.norm(O[e,:,10:13],axis=1); g=O[e,:,60]
        tmax=int(np.argmax(hz))
        rows.append((e, hz.max(), hz[-1], hz.max()-hz[-1], tmax, hq[tmax], hq[-1], d[tmax:].mean(), g[tmax:].mean(), g[-1]))
    return pd.DataFrame(rows, columns=['ep','hzmax','hzend','drift','tmax','hq_at_max','hq_end','d_after','g_after','g_end'])
S_tr=hold_stats(tr['obs']); S_tg=hold_stats(tg['obs'])
print("TRAIN summary (success eps):"); print(S_tr[tr['success']==1].describe().loc[['mean','std','min','max']].round(3))
print("TARGET summary (success eps):"); print(S_tg[tg['success']==1].describe().loc[['mean','std','min','max']].round(3))
print("TARGET all:"); print(S_tg.round(3).to_string())
```