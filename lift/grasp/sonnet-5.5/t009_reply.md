HYPOTHESIS: the target's gripper fingers respond differently to the same close command (finger 57, qpos index 57, ends at about -0.026 vs -0.021 when holding), so the grasp is asymmetric or weaker and shifts the cube; in the hard episodes this leaves the gripper too high and the cube slips.

The ep 6 timeline shows the target hand stuck at 0.831 m where the training hand descends to 0.811 m, and the fingers close asymmetrically (0.015 / -0.034 vs 0.022 / -0.026). In held phases finger 57 is consistently about 5 mm more open in the target, with finger 56 unchanged. To test whether the gripper actuation dynamics changed, I'll regress finger velocity response on the gripper action, finger position and velocity in no-contact closing steps of the training data, then compare residuals for each finger in the target.

```python
def grip_features(O, A, mask_fn):
    # transitions t -> t+1 for fingers; features: a7_t, q_t, qd_t
    out = {}
    for f,(qi,vi) in enumerate([(56,58),(57,59)]):
        X=[];Y=[]
        for e in range(O.shape[0]):
            q=O[e,:,qi]; v=O[e,:,vi]; a=A[e,:,7]
            m = mask_fn(O[e])[:-1]
            Xe = np.stack([a[:-1], q[:-1], v[:-1], np.ones(499)],1)[m]
            Ye = (v[1:]-v[:-1])[m]
            X.append(Xe); Y.append(Ye)
        out[f]=(np.concatenate(X), np.concatenate(Y))
    return out
free = lambda o: (np.linalg.norm(o[:,7:10],axis=1)>0.05)
Gtr = grip_features(tr['obs'], tr['actions'], free)
Gtg = grip_features(tg['obs'], tg['actions'], free)
for f in range(2):
    Xt,Yt = Gtr[f]; c,*_ = np.linalg.lstsq(Xt,Yt,rcond=None)
    Xg,Yg = Gtg[f]
    print('finger',f,'n tr/tg',len(Yt),len(Yg),'coef',c.round(4),'R2 tr',(1-((Yt-Xt@c)**2).sum()/((Yt-Yt.mean())**2).sum()).round(4),
          'resid mean/std tr',(Yt-Xt@c).mean().round(5),(Yt-Xt@c).std().round(5),'tg',(Yg-Xg@c).mean().round(5),(Yg-Xg@c).std().round(5))
# fingers in contact: cube held (is_success) compare static finger positions as function of cube yaw
def yaw(q):  # x,y,z,w
    return np.arctan2(2*(q[...,3]*q[...,2]+q[...,0]*q[...,1]), 1-2*(q[...,1]**2+q[...,2]**2))
for e in [1,2,4,19]:
    print(e,'cube yaw held tr/tg (deg)', np.degrees(yaw(O_tr[e,300:,3:7])).mean().round(1), np.degrees(yaw(O_tg[e,300:,3:7])).mean().round(1),
          'eef yaw-ish', O_tr[e,300:,48:52].mean(0).round(3), O_tg[e,300:,48:52].mean(0).round(3))
```