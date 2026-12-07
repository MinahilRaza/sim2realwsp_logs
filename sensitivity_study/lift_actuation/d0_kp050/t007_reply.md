HYPOTHESIS: Halved joint stiffness (kp 50 to about 25) stretches the arm's time scale by sqrt(2) while the gripper is unchanged; the network reads the smaller joint velocities as a different phase of the descent and closes about 4-5 mm too high, and the slower arm then descends less during closure, so it grasps the top edge and the cube hangs low or slips.

Counterfactual: feeding the target states with velocities times sqrt(2) lowers the gripper command by about 0.08-0.10, and on the recorded slope (0.04 per step) this means closing about 2 steps later, i.e. about 3-4 mm lower (1.6 mm descent per step); scaling the training velocities down by sqrt(2) makes it close 1-3 steps earlier in 5 of 6 episodes. So the velocity pathway carries much of the early closing. Scaling acceleration alone moves it the other way, so I must check that the "acc times 2" mapping is even right, since the end-of-step acceleration is not simply proportional. I now fit acceleration = c_a * previous action + c_v * velocity in both environments (a data regression), derive the mapping from target to training-equivalent velocity and acceleration, and break the gripper sensitivity down per joint and per input group to see which inputs matter.

```python
def accfit(d, n):
    res=[]
    for j in range(7):
        X=[];y=[]
        for e in range(len(d['obs'])):
            o=d['obs'][e]; a=d['actions'][e]; g=np.linalg.norm(o[:,F['gripper_to_cube_pos']],axis=1)
            for t in range(3,499):
                if g[t]<0.06: continue
                X.append([a[t-1,j], o[t,F['joint_vel']][j], np.sign(o[t,F['joint_vel']][j])]); y.append(o[t,F['joint_acc']][j])
        X=np.array(X); y=np.array(y); c=np.linalg.lstsq(X,y,rcond=None)[0]; r=y-X@c
        res.append((c[0],c[1],c[2],1-r.var()/y.var(),y.std()))
    print(n); [print('  j%d c_a %.3f c_v %.3f fric %.3f R2 %.3f acc sd %.3f'%((j,)+r)) for j,r in enumerate(res)]
    return np.array(res)
Atr=accfit(tr,'train'); Atg=accfit(tg,'target')
# theory: end-of-step acc = kp(.05a - dq) - kd v_end
for kp in (50,25):
    w=np.sqrt(kp); t=.05; E=np.exp(-w*t)
    # with start v0, x: x=1-(1+wt)E ...
    print('kp',kp,'acc at step end per a from rest', .05*kp*(1-w*t)*E)
# mean acc in steady descent (j1,j3) both envs at same phase (relz 0.03-0.10, a1==1)
for n,d in (('train',tr),('target',tg)):
    S=[]
    for e in range(len(d['obs'])):
        o=d['obs'][e]; a=d['actions'][e]
        for t in range(20,499):
            rz=o[t,F['eef_pos']][2]-o[t,2]
            if 0.03<rz<0.10 and a[t,1]>=1 and a[t,3]>=1 and a[t,7]<0 and o[t-1,F['joint_vel']][1]>.1: S.append(np.r_[o[t,F['joint_vel']],o[t,F['joint_acc']]])
    S=np.array(S); print(n,'steady descent n',len(S),'vel',S[:,:7].mean(0),'acc',S[:,7:].mean(0))
# sensitivity of a7 and a1,a3 to each input group per normalized sd, on target closing states (2-8 steps before close)
pts=np.array([tg['obs'][e][int(ctg[e][0])-k] for e in range(20) for k in (2,4,6)])
base=np.array([policy_act(W,p[None])[0] for p in pts])
for lab,sl in list(F.items())+[('j%d vel'%j, slice(31+j,32+j)) for j in range(7)]:
    pr=pts.copy().astype(float); sd=np.sqrt(NORM['obs_var'][sl]+NORM['epsilon']) if False else np.sqrt(np.atleast_1d(NORM['obs_var'])[sl])
    pr[:,sl]-= 0.5*sd; 
    d_=np.array([policy_act(W,p[None])[0] for p in pr])-base
    print('%-22s da7 %+.3f  da1 %+.3f da3 %+.3f (mean change for -0.5 sd)'%(lab,d_[:,7].mean(),d_[:,1].mean(),d_[:,3].mean()))
```