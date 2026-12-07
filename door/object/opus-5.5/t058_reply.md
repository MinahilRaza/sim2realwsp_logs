HYPOTHESIS: The target door mechanism has return springs, which training lacks or has only weakly. They act at least on the handle (restoring torque toward 0) and possibly on the door hinge as a door closer. The policy, trained on a handle that stays where it is pushed, does not keep enough pressure on the lever: the lever escapes, the handle springs back, and the policy's actions weaken in the displaced states that follow.

The data are clear about the handle. In training the handle angle never drops faster than 0.005 rad/step anywhere in 0.1-1.45 rad (0 of 8738 steps; minimum -0.012). In the target it drops faster than 0.005 rad/step on 14% of those steps, with drops up to 0.098 rad/step, and after the door opens the handle sags (episode 0: 1.52 → 1.14 rad). The door may also be spring-loaded: in target episode 7 the hinge closed from 0.28 back to 0.18 rad. A door closer matters a lot because success is judged at step 500, so the door must still be held open at the end. I will compare how often, and how fast, the hinge angle decreases in each environment while the door is unlatched. Clear closing motion in the target but not in training would confirm a hinge spring as well.

```python
for name,o in [('train',otr),('target',otg)]:
    g=o[:,:,hg][...,0]; dg=np.diff(g,axis=1)
    for lo,hi in [(0.05,0.2),(0.2,0.35),(0.35,0.41)]:
        s=(g[:,:-1]>lo)&(g[:,:-1]<hi)
        if s.sum(): print(f'{name} hinge[{lo},{hi}) n={s.sum():5d} frac dg<-0.002 {(dg[s]<-0.002).mean():.3f} frac dg<-0.005 {(dg[s]<-0.005).mean():.3f} min {dg[s].min():.4f} median {np.median(dg[s]):+.4f}')
e=7; t=np.arange(150,500,20)
print('tg ep7 t',t); print(' hinge',otg[e,t,hg][:,0].round(3)); print(' hq   ',otg[e,t,hq][:,0].round(2)); print(' dist ',np.linalg.norm(otg[e,t,S('handle_to_eef_pos')],axis=-1).round(3))
print(' a0-3', atg[e,t,:4].round(2).T)
```