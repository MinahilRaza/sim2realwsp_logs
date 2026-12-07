HYPOTHESIS: The target has a 2-step action delay plus a softer arm (kp ≈ 37.5 instead of 50). The policy's high-gain joint_vel/joint_acc feedback (which dominates its gripper and arm outputs during grasp and hold) is then out of phase, so it oscillates, mis-times the close/lift and opens while holding.

Ablation shows that in hold states joint_acc is the largest contributor to the gripper output (rms 0.65) and, with joint_vel, to every arm output, while in approach both matter little and gripper_to_cube matters most. The gripper responds with the same step whether the command is 0.05 or 0.8, so only its sign acts and long open half-cycles matter. Next I verify the physical acc model (acc = kp(target − q) − kd·qd), which fixes kp, kd independently. I also check the model residuals while holding to see whether there is extra payload. Then I look at the close/lift phase in the failed episodes step by step. If kp comes out at ~37.5 in all joints and the hold residual is as small as in training, no further dynamics change is needed to explain the failures.

```python
# acc model: acc[t+1] = kp*(0.05*a_delayed - (q[t+1]-q[t])) - kd*qd[t+1]
def accfit(Ob,Ac,d,sel):
    r=[]
    for j in range(7):
        X1=[];Y=[]
        for e in range(Ob.shape[0]):
            for t in range(max(d,1),499):
                if sel(Ob,e,t):
                    X1.append([0.05*Ac[e,t-d,j]-(Ob[e,t+1,10+j]-Ob[e,t,10+j]),Ob[e,t+1,31+j]]);Y.append(Ob[e,t+1,38+j])
        X1=np.array(X1);Y=np.array(Y);c=np.linalg.lstsq(X1,Y,rcond=None)[0];res=Y-X1@c
        r.append((c[0],-c[1],1-res.var()/Y.var(),res.std()))
    return np.array(r),len(Y)
free=lambda Ob,e,t: t<60
hold=lambda Ob,e,t: Ob[e,t,2]>0.84
for nm,Ob,Ac,d in [('train',O,A,0),('target',P,B,2)]:
    for pn,sel in [('free',free),('hold',hold)]:
        r,n=accfit(Ob,Ac,d,sel); print(nm,pn,n,'kp',r[:,0],'kd',r[:,1],'R2',r[:,2],'res',r[:,3])
# hold slip: cube velocity relative to eef while held: d(gripper_to_cube)/dt and finger width drift
for nm,Ob in [('train',O),('target',P)]:
    h=(Ob[:,:-1,2]>0.84)&(Ob[:,1:,2]>0.84)
    dg=(Ob[:,1:,7:10]-Ob[:,:-1,7:10])[h]; dw=(fw(Ob)[:,1:]-fw(Ob)[:,:-1])[h]
    print(nm,'hold steps',h.sum(),'slip rms per step (mm)',1e3*np.sqrt((dg**2).mean(0)),'width drift mean (mm/step)',1e3*dw.mean(),'std',1e3*dw.std())
# cube response when pushed/free: table friction etc. first contact frames
for i in [0,2,12,13,18]:
    print('\nseed',ta['seed'][i],'succ',bool(ta['success'][i]))
    for nm,Ob,Ac in [('ta',P,B),('tr',O,A)]:
        t=np.arange(70,135,4)
        print(nm,'grip2cube mm x',np.round(1e3*Ob[i,t,7]).astype(int),'y',np.round(1e3*Ob[i,t,8]).astype(int),'z',np.round(1e3*Ob[i,t,9]).astype(int))
        print(nm,'fw mm',np.round(1e3*fw(Ob[i,t])).astype(int),'cmd',np.round(Ac[i,t,7],1))
        print(nm,'cubez',np.round(1e3*(Ob[i,t,2]-.8)).astype(int),'cube x',np.round(1e3*Ob[i,t,0]).astype(int),'eef z',np.round(1e3*(Ob[i,t,47]-.8)).astype(int))
```