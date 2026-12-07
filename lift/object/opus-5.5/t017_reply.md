HYPOTHESIS: The target cube is larger and much heavier. Its unanticipated weight makes the policy's proportional height feedback sag ~0.9 cm during the hold (cube near or below 0.84 m). The larger cube also gets clipped by the open fingers on approach when the lateral offset is ≳1.4 cm, which triggers premature closing.

My joint-acc contact detector was noisy: it fired at step 50 in several episodes, apparently on an approach-phase transient, and my "high" label was inverted. Still, episodes 2, 6, 16 and 18 show a contact with the gripper fully open (sep 0.080) at dz ≈ −0.034 to −0.036 with a lateral offset of 1.4-2.0 cm. These are exactly the episodes with the missed or delayed grasps. Next I will use a cleaner detector: the first step after 60 at which the cube is displaced by more than 0.7 mm while the gripper is still open (sep > 0.075). I will compare how often such open-gripper top collisions happen in training versus the target, and the dz/lateral offset at which they occur. If they are rare in training (smaller cube) but ~20% in the target, cube size is confirmed as the cause of the approach problem. Then I decide whether it is worth a second edit beyond the main weight-compensation fix.

```python
def open_collision(D,nE):
    rows=[]
    for e in range(nE):
        o=D['obs'][e]; a=D['actions'][e]; sep=o[:,56]-o[:,57]
        disp=np.linalg.norm(o[:,0:3]-o[60,0:3],axis=1)
        T=np.where((np.arange(500)>60)&(disp>0.0007))[0]
        t=T[0] if len(T) else -1
        rows.append(dict(ep=e,t=t,sep=sep[t],dz=o[t,9],dxy=np.linalg.norm(o[t,7:9]),open_coll=(sep[t]>0.075) and o[t,9]<-0.02,
                         succ=D['success'][e],ret=D['episode_return'][e],half=o[0,2]-0.81))
    return pd.DataFrame(rows)
oct_=open_collision(tr,100); ocg=open_collision(tg,20)
print('TRAIN open-gripper collisions: %d/100; success|coll %.2f ret|coll %.1f; ret|no %.1f'%(oct_.open_coll.sum(), oct_[oct_.open_coll].succ.mean() if oct_.open_coll.any() else np.nan, oct_[oct_.open_coll].ret.mean() if oct_.open_coll.any() else np.nan, oct_[~oct_.open_coll].ret.mean()))
print('TARGET open-gripper collisions: %d/20'%ocg.open_coll.sum())
print(ocg.round(4).to_string())
print(oct_[oct_.open_coll].round(4).to_string())
```