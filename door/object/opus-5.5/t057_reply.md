HYPOTHESIS: The target handle has an added or much stronger return spring and/or more friction. It does not yield at first contact, it springs back whenever it is not held, and it resists more as it turns. Under that load the lever does not stay inside the open fingers and the gripper loses it near 0.9-1.0 rad, with the policy's actions weakening as it drifts off.

Engagement in matched episode 13 is nearly the same in both environments. In training the lever enters the opened fingers and holds one finger at 0.039 m despite "close" commands. In the target the handle sticks for 10 steps, then jumps (stiction), and the fingers then close symmetrically, so the lever is not blocking them. The gripper response itself is hard to model from command signs, so I will not rely on it.

I need a cleaner test of whether the training handle has any return spring. I will compare how often, and how fast, the handle angle decreases during the turn (0.1 < angle < 1.5, latched) in each environment. I will also look at what the handle does after the door opens in successful episodes of both environments, where the gripper usually stays nearby but stops actively pushing the lever. If training handles hold their angle while target handles drift back, the target has a restoring torque that training lacks, which confirms the spring hypothesis and gives a size for it.

```python
for name,o in [('train',otr),('target',otg)]:
    h=o[:,:,hq][...,0]; dh=np.diff(h,axis=1); hgv=o[:,:-1,hg][...,0]
    s=(h[:,:-1]>0.1)&(h[:,:-1]<1.45)
    print(f'{name}: steps 0.1<hq<1.45 n={s.sum()}  frac dhq<-0.005: {(dh[s]<-0.005).mean():.3f}  frac dhq<-0.02: {(dh[s]<-0.02).mean():.3f}  min dhq {dh[s].min():.3f}')
# after door open: hinge>0.3; handle behaviour
for name,o,eps in [('train',otr,range(0,8)),('target',otg,[0,1,7,19])]:
    for e in eps:
        hgv=o[e,:,hg][:,0]; h=o[e,:,hq][:,0]; d=np.linalg.norm(o[e,:,S('handle_to_eef_pos')],axis=-1)
        if (hgv>0.1).any():
            t0=np.argmax(hgv>0.1); tt=np.clip(t0+np.array([0,20,50,100,200,300]),0,499)
            print(f'{name} ep{e} t(hinge>0.1)={t0} hq {h[tt].round(2)} hinge {hgv[tt].round(2)} dist {d[tt].round(3)}')
```