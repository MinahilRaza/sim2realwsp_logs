HYPOTHESIS: In the target the handle lever slips out from between the open fingers during the turn, so the fingers close freely and symmetrically and the eef ends up about 2 cm off the lever. Turning then slows as the angle rises, which suggests a restoring torque, and right after the latch releases (about 1.0 rad) the policy's actions collapse, so it never pulls the door.

Matched episode 3 shows the mechanism. Target turning is training-like up to about 0.5 rad, then slows (1.05 rad at t=150 vs 1.53 in training). The latch actually releases in the target (hinge 0.04 at t=150-200), but instead of pulling (training: a2 and a3 about 1.0) the policy's actions fall to around 0. The door re-latches and the handle springs back.

The target fingers also close steadily (0.068 → 0.016 m) even though the commands are mostly "open". In training they stay at about 0.04-0.06 with mixed commands, which fits the lever sitting between the fingers and blocking their closure in training but not in the target.

Before blaming force, I need to rule out a kinematic change of the handle, such as a different lever axis, length, or turning direction. I will compare handle_pos as a function of handle_qpos in both environments, and door_pos as a function of hinge angle. If the handle site traces the same path in both, the geometry is unchanged and the difference is in forces or contact. If it differs, the policy is chasing a lever that moves differently.

```python
def kin(o, name):
    h=o[:,:,hq][...,0]; hp=o[:,:,S('handle_pos')]; hp0=hp[:,:1]; dhp = hp-hp0
    hgv=o[:,:,hg][...,0]
    print(name)
    for c in [0.3,0.6,0.9,1.2,1.5]:
        s=(np.abs(h-c)<0.03)&(hgv<0.005)
        if s.sum(): print(f'   hq~{c}: handle_pos - start = {dhp[s].mean(0).round(4)} (n={s.sum()})')
    dp=o[:,:,S('door_pos')]-o[:,:1,S('door_pos')]
    for c in [0.1,0.2,0.3]:
        s=(np.abs(hgv-c)<0.01)
        if s.sum(): print(f'   hinge~{c}: |door_pos shift| = {np.linalg.norm(dp[s],axis=-1).mean().round(4)} (n={s.sum()})')
kin(otr[:20],'TRAIN first20'); kin(otg,'TARGET')
# per-episode matched check at hq~0.6
for e in range(5):
    for name,o in [('tr',otr),('tg',otg)]:
        h=o[e,:,hq][:,0]; i=np.argmin(np.abs(h-0.6)); 
        print(e,name,'hq',h[i].round(3),'dhandle',(o[e,i,S('handle_pos')]-o[e,0,S('handle_pos')]).round(4))
```