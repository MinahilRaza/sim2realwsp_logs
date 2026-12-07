HYPOTHESIS: The target handle has a strong return spring and/or high friction, which training does not have, so turning needs much more sustained force. Around 0.9 rad the resisting torque pushes the gripper off the handle, the eef-handle distance grows, and the policy's turning actions weaken in these unfamiliar states. The handle then springs back.

When the gripper is away from the handle in the target, the handle returns to 0 quickly. From 0.05-0.3 rad it moves at -0.039 rad/step, and from 0.3-0.7 rad at -0.09 rad/step. In training the handle is never seen released at a positive angle while the gripper is far. In the slip of target episode 2 the handle stalls at 0.918 rad, the distance rises from 0.042 to 0.063 m, and the handle is slowly pushed back while the policy's actions are much weaker than in training at the same angle. I need three things:
1. Whether the training handle has any return spring at all, from the failed or released training episodes.
2. How turning speed per unit action compares in the two environments.
3. Whether, binned by handle angle, the policy commands weaker turning actions in the target.

If target actions at matched handle angles are clearly weaker and less saturated than in training, the failure is partly the policy reacting to off-distribution states. If they are equally strong but the handle turns more slowly, the resistance alone explains it and the fix needs a stronger push.

```python
def turn_phase(o,a,name):
    h=o[:,:,hq][...,0]; dh=np.diff(h,axis=1); d=np.linalg.norm(o[:,:,S('handle_to_eef_pos')],axis=-1)
    w=o[:,:,gq][...,0]-o[:,:,gq][...,1]; hgv=o[:,:,hg][...,0]
    print(name)
    for lo,hi in [(0.05,0.3),(0.3,0.6),(0.6,0.8),(0.8,0.95),(0.95,1.2),(1.2,1.5)]:
        s=(h[:,:-1]>=lo)&(h[:,:-1]<hi)&(hgv[:,:-1]<0.05)
        if s.sum()==0: continue
        A=a[:,:-1][s]
        print(f'  hq[{lo},{hi}) n={s.sum():5d} dhq/step {dh[s].mean():+.4f} dist {d[:,:-1][s].mean():.3f} width {w[:,:-1][s].mean():.3f} '
              f'a_mean {A[:,:7].mean(0).round(2)} grip {A[:,7].mean():+.2f}')
turn_phase(otr,atr,'TRAIN(100)'); turn_phase(otg,atg,'TARGET(20)')
turn_phase(otg[[1,19]],atg[[1,19]],'TARGET successes 1,19')
# training handle release events: handle >0.1 and dist increasing beyond 0.06
h=otr[:,:,hq][...,0]; d=np.linalg.norm(otr[:,:,S('handle_to_eef_pos')],axis=-1)
s=(h[:,:-1]>0.1)&(d[:,:-1]>0.055)&(otr[:,:-1,hg][...,0]<0.02)
print('train released-ish steps', s.sum(), 'mean dhq', np.diff(h,axis=1)[s].mean() if s.sum() else None)
print('train ep11 hq every 25:', otr[11,::25,hq].ravel().round(3)); print('train ep11 dist:', d[11,::25].round(3))
```