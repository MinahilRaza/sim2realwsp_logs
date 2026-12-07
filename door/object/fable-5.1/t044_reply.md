HYPOTHESIS: The target handle has extra resistance to starting its turn (e.g. joint friction/inertia): contact at t≈43 no longer turns the lever immediately, the policy sees an unexpected state (handle_qpos still 0, eef overshooting in x by 1.5 cm, fingers closing), pushes only half as hard afterwards, and slides off the lever at ~0.9 rad before the latch releases.

In ep2 the eef trajectories are identical until t≈45; the training lever starts turning at t≈43 while the target lever stays at 0 until t≈52, then turns at the same rate. Because the handle lags, the policy's actions diverge (a7 flips to +0.58 at t=50, joint commands drop to ~0.5 instead of saturating at +1), the eef overshoots in x and the gripper closes (0.040 vs 0.009), and the handle stalls at 0.92 rad. Now I quantify this across all 20 pairs: (i) latch release angle in training (handle angle when hinge exceeds 0.1), (ii) delay between first lever contact and the start of turning, (iii) lever geometry from handle_pos vs handle_qpos (same in both envs?), (iv) the gripper integrator model (does gripper qpos integrate sign(a7)?), and (v) the magnitude of the joint push commands in the turning phase in both envs. If the lever geometry is identical and only the start delay/ push magnitude differ, the "harder-to-turn handle" hypothesis holds.

```python
# (i) latch release angle
rel=[]
for e in range(100):
    h=Otr[e,:,6]; idx=np.where(h>0.1)[0]
    if len(idx): rel.append(Otr[e,idx[0],13])
print('TR handle angle at hinge>0.1: min %.2f median %.2f max %.2f (n=%d)'%(np.min(rel),np.median(rel),np.max(rel),len(rel)))
rel2=[(e,Otg[e,np.where(Otg[e,:,6]>0.1)[0][0],13]) for e in range(20) if (Otg[e,:,6]>0.1).any()]
print('TG handle angle at hinge>0.1:', [(e,round(float(v),2)) for e,v in rel2])
# (iii) lever geometry: handle_pos - door_pos z vs handle_qpos
for name,O in (('TR',Otr[:20]),('TG',Otg)):
    hz=(O[:,:,5]-O[:,:,2]).reshape(-1); hq=O[:,:,13].reshape(-1)
    for lo,hi in ((0,0.05),(0.45,0.55),(0.85,0.95),(1.5,1.6)):
        m=(hq>lo)&(hq<hi)
        if m.sum(): print(name, f'handle q in [{lo},{hi}]: rel z mean {hz[m].mean():.4f} std {hz[m].std():.4f} n={m.sum()}')
# (ii) start delay: time when dist<0.03 (contact) vs time when handle>0.02
for e in range(20):
    for name,O in (('TR',Otr),('TG',Otg)):
        d=np.linalg.norm(O[e,:,10:13],axis=1); tc=np.argmax(d<0.035); th=np.argmax(O[e,:,13]>0.02)
        print(f'ep{e} {name}: contact(d<.035) t={tc} handle>0.02 t={th} delay={th-tc}', end=' | ')
    print()
# (iv) gripper model: a7 vs grip qpos early
e=2
print('t a7 grip qvel:', [(t, round(float(Atr[e,t,7]),2), round(float(Otr[e,t,60]),3), round(float(Otr[e,t,62]),3)) for t in range(28,56,2)])
```