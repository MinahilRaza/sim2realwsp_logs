HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's approach lands the fingertips on the loop/rim while still inboard, and its continued saturated downward push creates friction that stops the outward slide, so the hand never reaches the bar.

A constant +z offset gated only on clearance would also cancel the final descent onto the bar (the policy's descent intent there is only −6…−14 mm/step), so the gate needs a third condition that distinguishes "blocked by the structure" from "descending freely": the hand's vertical velocity, which is a linear function of the joint-velocity inputs (ż = Jz·q̇ with a nearly constant Jz row over the approach configurations). Gate = (grip site less than 3.5 cm above the handle plane) ∧ (pot not lifted) ∧ (not descending faster than ~1 mm/step) → add a +z joint action; this produces small hops along the structure while the policy's outward push slides the fingers to the bar, stays off during free descent, lift and hold, and only needs 5 layer-0 and 2 layer-1 units. I now verify that a fixed Jz row estimates the vertical eef velocity well over the recorded states, then build the edit (cheapest units 7, 20, 230, 88, 221 / 150, 155), apply it in memory, and check its behaviour on recorded states: gate on in the stall states with net upward intent, off during free descents, lift and hold, and small action changes elsewhere.

```python
# Jz row quality
Jz0=np.array([jac(q,B0,np.pi/2)[2] for q in cfg0[::5]]); Jz1=np.array([jac(q,B1,-np.pi/2)[2] for q in cfg1[::5]])
Jz0m=Jz0.mean(0); Jz1m=Jz1.mean(0)
print('Jz0 mean',Jz0m.round(3),'std',Jz0.std(0).round(3)); print('Jz1 mean',Jz1m.round(3),'std',Jz1.std(0).round(3))
# estimate zdot from joint_vel inputs on training states t<120 and compare with actual dz/dt
Ochk=o_tr[:,0:120].reshape(-1,119); dz0=(o_tr[:,1:121,56]-o_tr[:,0:120,56]).reshape(-1)/0.05; dz1=(o_tr[:,1:121,106]-o_tr[:,0:120,106]).reshape(-1)/0.05
est0=Ochk[:,40:47]@Jz0m; est1=Ochk[:,90:97]@Jz1m
print('zdot estimate vs actual (m/s): arm0 corr %.3f, rms err %.4f (rms actual %.4f); arm1 corr %.3f, rms err %.4f (rms %.4f)'%(np.corrcoef(est0,dz0)[0,1],np.sqrt(np.mean((est0-dz0)**2)),np.sqrt(np.mean(dz0**2)),np.corrcoef(est1,dz1)[0,1],np.sqrt(np.mean((est1-dz1)**2)),np.sqrt(np.mean(dz1**2))))
# is joint_vel the velocity at the obs time (consistent with dz over the NEXT step or previous)? check lag
dzp0=(o_tr[:,1:121,56]-o_tr[:,0:120,56]).reshape(-1)/0.05
prev0=np.concatenate([np.zeros((100,1)),o_tr[:,1:120,56]-o_tr[:,0:119,56]],axis=1).reshape(-1)/0.05
print('corr with next-step dz %.3f, with previous-step dz %.3f'%(np.corrcoef(est0,dzp0)[0,1],np.corrcoef(est0,prev0)[0,1]))
# distribution of zdot in free descent (training approach states with up>-0.035, pre-grasp) and in stall states
fd=[]
for e in range(100):
    for which,col,c,rs in [(0,2,54,13),(1,3,104,16)]:
        g=pf[e,col]; tmax=g if g>0 else 100
        for t in range(5,tmax):
            if o_tr[e,t,rs+2]>-0.035: fd.append(est0[e*120+t] if which==0 else est1[e*120+t])
fd=np.array(fd); print('train pre-grasp states with up>-3.5cm: zdot est pct 10/25/50/75/90 (mm/step):',(np.percentile(fd,[10,25,50,75,90])*50).round(2), 'n',len(fd))
st=np.array([ (o_tg[i,t,40:47]@Jz0m if which==0 else o_tg[i,t,90:97]@Jz1m) for i,t,which in stall]); print('stall states zdot est pct 10/50/90 (mm/step):',(np.percentile(st,[10,50,90])*50).round(2))
```