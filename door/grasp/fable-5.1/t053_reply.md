HYPOTHESIS: the door mechanism differs in the target (latch release angle, hinge damping/return force, or handle friction) rather than the arm or gripper; the policy's hooked-pull then loses the handle more often.

The turn-phase hand placement is nearly identical in both environments (dx≈0, dy≈-0.011, fingers ≈0.032), so the approach and turn are unaffected; differences appear only when the door starts moving (pull phase: hand 5 mm further in y, fingers 5 mm more open, ending fully open). To pin down the mechanism I'll measure the latch and hinge behaviour statistically: the handle angle at which the hinge first exceeds 0.03 rad (latch release), the hinge velocity vs hand velocity along the pull direction (door inertia/damping), and whether the door moves back when the hinge velocity is small (return force), in all episodes of both environments.

```python
def latch_stats(O):
    rows=[]
    for e in range(O.shape[0]):
        hz=O[e,:,6]; hq=O[e,:,13]
        if (hz>0.03).any():
            t=int(np.argmax(hz>0.03)); rows.append((e,t,hq[t],hz[t-1]))
        else: rows.append((e,-1,np.nan,np.nan))
    return pd.DataFrame(rows,columns=['ep','t_unlatch','hq_at_unlatch','hz_before'])
L1=latch_stats(tr['obs']); L2=latch_stats(tg['obs'])
print("train hq at unlatch: mean %.3f std %.3f min %.3f max %.3f"%(L1.hq_at_unlatch.mean(),L1.hq_at_unlatch.std(),L1.hq_at_unlatch.min(),L1.hq_at_unlatch.max()))
print("target hq at unlatch: mean %.3f std %.3f min %.3f max %.3f"%(L2.hq_at_unlatch.mean(),L2.hq_at_unlatch.std(),L2.hq_at_unlatch.min(),L2.hq_at_unlatch.max()))
print(L2.round(3).to_string())
# hinge velocity when hand velocity ~0 and door open > 0.05 (return force test)
for O,lab_ in [(tr['obs'],'train'),(tg['obs'],'target')]:
    hz=O[:,:,6]; dhz=hz[:,1:]-hz[:,:-1]
    eef=O[:,:,49:52]; v=np.linalg.norm(eef[:,1:]-eef[:,:-1],axis=2)
    m=(hz[:,:-1]>0.05)&(hz[:,:-1]<0.39)&(v<0.0005)
    print(lab_, "quasi-static hand, door open: n=",m.sum()," mean dhz/step=%.5f"%dhz[m].mean(), " frac negative=%.2f"%(dhz[m]<-1e-4).mean())
```