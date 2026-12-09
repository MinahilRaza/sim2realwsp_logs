HYPOTHESIS: The main cause is the target's ±0.15 velocity cap together with how the real Spot executes velocity commands. Its realised per-axis response differs from the simulated walker's in delay and possibly in gain: in rollout 15 the target backed off at about 0.9× and side-stepped at about 1.2× of command, while training backed off at about 1.2× command. So the robot passes closer to the box than the policy plans, and the arm knocks it.

Per-rollout distortion does not predict which target rollouts succeed (Spearman ρ ≈ 0, n = 16; successes 8.6° vs failures 8.6° in the first 30 s). So the cap's direction distortion is a uniform handicap, not the variable that decides individual outcomes. Outcomes seem to hinge on specific near-contact events, such as the arm knock in rollout 15 at t ≈ 2.4 s, when the robot was 4-8 cm closer to the box than at the matching point in training. There, the commanded direction was identical (all components saturated), but the realised velocity ratio differed. So I will measure the realised gain of each axis and direction (forward/backward, left/right, turn left/right) at saturated commands in both environments, using lag-aligned measured velocity over steady segments. If the gains differ systematically, e.g. training backs off at 1.2× while the target backs off at 0.9×, the realised paths differ even under Fix A, and a per-axis gain correction (row scaling) could be justified physically. If the gains match (≈1 in both), the path difference in rollout 15 was transient lag, and Fix A is complete for the command path.

```python
def sat_gain(u, y, d, thr, cap):
    L=len(u); idx=np.arange(d+15,L)
    stab=np.array([np.ptp(u[j-d-15:j-d+1]) for j in idx])<0.005
    uu=u[idx-d][stab]; yy=y[idx][stab]
    res={}
    for sg in [1,-1]:
        m=(np.sign(uu)==sg)&(np.abs(uu)>thr)
        res[sg]=(np.mean(yy[m])/np.mean(uu[m]) if m.sum()>50 else np.nan, int(m.sum()))
    return res
for nm,i,dtg,dtr in [('vx',0,7,3),('vy',1,19,1),('wz',2,8,1)]:
    acc={'tg':{1:[],-1:[]},'tr':{1:[],-1:[]}}
    U=[];Y=[]
    for c in C:
        u=c[f'cmd_vel[{i}]'].values; y=(c[f'lin_vel_b[{i}]'] if i<2 else c['ang_vel_b[2]']).values
        L=len(u); idx=np.arange(dtg+15,L); stab=np.array([np.ptp(u[j-dtg-15:j-dtg+1]) for j in idx])<0.005
        U.append(u[idx-dtg][stab]); Y.append(y[idx][stab])
    U=np.concatenate(U); Y=np.concatenate(Y)
    Ur=[];Yr=[]
    for k in range(100):
        n=int(tr['length'][k]); u=tr['vel_command'][k,:n,i]; y=(tr['base_lin_vel_b'][k,:n,i] if i<2 else tr['base_ang_vel_b'][k,:n,2])
        idx=np.arange(dtr+15,n); stab=np.array([np.ptp(u[j-dtr-15:j-dtr+1]) for j in idx])<0.005
        Ur.append(u[idx-dtr][stab]); Yr.append(y[idx][stab])
    Ur=np.concatenate(Ur); Yr=np.concatenate(Yr)
    for sg in [1,-1]:
        mt=(np.sign(U)==sg)&(np.abs(U)>0.149); mr=(np.sign(Ur)==sg)&(np.abs(Ur)>0.299)
        print('%s sign %+d: target gain %.3f (n=%d, meas %.3f)   train gain %.3f (n=%d, meas %.3f)'%(nm,sg, Y[mt].mean()/U[mt].mean(), mt.sum(), Y[mt].mean(), Yr[mr].mean()/Ur[mr].mean(), mr.sum(), Yr[mr].mean()))
```