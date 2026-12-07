HYPOTHESIS: The target gripper's command slews about 3x more slowly. The policy starts the carry through positive feedback from the arm's own joint velocities (mainly the shoulder, joint 1), which runs on arm time, unchanged in the target. So about 5–7 steps after the close command the arm moves off whether or not the slow fingers have reached the carton.

The finer swap shows the onset is carried by joint velocities rather than accelerations. Swapping velocities moves the carry drive from +0.07 to −0.114, while accelerations give −0.016. The effect is spread over joints, strongest for joint 1, which turns from +0.05 (descending) to −0.151 rad/s at the onset. So once the arm starts the carry motion, its own velocity sustains it. This is a closed-loop timing effect, so open-loop checks on recorded states cannot predict how each candidate changes onset time. The candidates are: brake recalibration (E1), anticipatory close (readout from unit 215, which rises about 10 steps before the close command), or a combination. To compare them on the closed-loop grasp, I will build a small data-fitted surrogate of the grasp phase. It combines the fitted linear joint dynamics, a local Jacobian for the grip site, the target gripper as a command integrator at the measured slew rate, and the carton fixed until contact. This is a model of the recorded data, not a physics engine. First I need to check that the observation channels behave as such a model assumes: joint_vel vs Δq per step, joint_acc vs Δvel, the local Jacobian fit for grip-site motion, and the target finger-gap model. Good fits (R² > 0.9) would justify the surrogate; poor fits would mean dropping it.

```python
o=tr['obs'][3]; q=o[:,14:21]; v=o[:,35:42]; acc=o[:,42:49]; eef=o[:,49:52]
dq=q[1:]-q[:-1]
for lag in [0,1]:
    # v[t] vs dq ending at t (q[t]-q[t-1]) *20
    a_=v[1+lag:]; b_=dq[:len(dq)-lag]*20 if lag==0 else dq[:-lag]*20
    n=min(len(a_),len(b_)); c=np.corrcoef(a_[:n].ravel(),b_[:n].ravel())[0,1]
    print('lag',lag,'corr(joint_vel[t+lag], 20*(q[t]-q[t-1]))',round(c,4),' ratio',round((a_[:n]*b_[:n]).sum()/(b_[:n]**2).sum(),3))
dv=v[1:]-v[:-1]
print('corr(joint_acc[t], 20*(v[t]-v[t-1]))',round(np.corrcoef(acc[1:].ravel(),(dv*20).ravel())[0,1],3),' ratio',round((acc[1:]*dv*20).sum()/((dv*20)**2).sum(),3))
# local jacobian fit near grasp for several episodes
r2s=[]
for e,t0 in list(closeT.items())[:20]:
    o=tr['obs'][e]; q=o[:,14:21]; eef=o[:,49:52]
    sl=slice(max(t0-25,1),min(t0+25,499))
    DQ=(q[sl]-q[sl.start-1:sl.stop-1]); DE=(eef[sl]-eef[sl.start-1:sl.stop-1])
    J,*_=lstsq(DQ,DE,rcond=None); pred=DQ@J; r2s.append(1-((DE-pred)**2).sum()/((DE-DE.mean(0))**2).sum())
print('local Jacobian fit R2 near grasp: median %.3f min %.3f'%(np.median(r2s),np.min(r2s)))
# per-joint dynamics on target data near grasp: dq_{t+1}=A dq_t + B*0.05a_t
for nm,d in [('TR',tr),('TG',tg)]:
    Q=d['obs'][:,:,14:21]; Aa=np.clip(d['actions'][:,:,:7],-1,1); res=[]
    for j in range(7):
        y=(Q[:,2:,j]-Q[:,1:-1,j]).ravel(); X=np.stack([(Q[:,1:-1,j]-Q[:,:-2,j]).ravel(),0.05*Aa[:,1:-1,j].ravel()],1)
        c,*_=lstsq(X,y,rcond=None); r2=1-((y-X@c)**2).sum()/((y-y.mean())**2).sum(); res.append((round(c[0],3),round(c[1],4),round(r2,3)))
    print(nm,'per joint (A,B,R2):',res)
```