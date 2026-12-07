HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm's velocity response is only ≈0.62× of training for the same commands (2-step dead time, half stiffness), so the cue fires too early and the coordination breaks.

The relative-position field is now exact: milk_to_eef_pos[t] = R(eef_quat[t])ᵀ(milk_pos[t−1] − eef_pos[t]) — only the carton pose is lagged, the hand pose is current (error 0.0). I will confirm the same lag structure for milk_to_eef_quat, then fit the finger dynamics (both finger joints and their velocities as a function of the gripper command history, with position limits) and the joint_acc filter (relation of the recorded acceleration to the velocity differences), which completes the surrogate observation model.

```python
# milk_to_eef_quat with milk lag 1, eef current
er=[]
for t in range(2,500):
    p=qmul(qinv(o[t,52:56]), o[t-1,10:14]); r=o[t,3:7]; er.append(min(np.abs(p-r).max(), np.abs(p+r).max()))
print('rel quat (eef current, milk lag1) max err', np.max(er))
# fingers
G = tr['obs'][:, :, 60:64]; A7 = tr['actions'][:, :, 7]
print('finger1 vs finger2: corr', np.corrcoef(G[:,:,0].ravel(), G[:,:,1].ravel())[0,1], 'ratio', np.round(np.median(G[:,:,1]/np.maximum(G[:,:,0],1e-4)),3), 'range f1', G[:,:,0].min(), G[:,:,0].max(), 'range f2', G[:,:,1].min(), G[:,:,1].max())
print('init finger', G[:3,0,:])
# regress fvel[t+1] on fvel[t], sign(a7[t]), sign(a7[t-1]), sign(a7[t-2]), f[t]
X=[];Y=[]
for e in range(100):
    for t in range(3,499):
        if G[e,t,0]>0.002 and G[e,t,0]<0.0395:  # away from limits
            X.append([G[e,t,2], np.sign(A7[e,t]), np.sign(A7[e,t-1]), np.sign(A7[e,t-2]), A7[e,t], 1.0]); Y.append(G[e,t+1,2])
X=np.array(X);Y=np.array(Y); c,_,_,_=lstsq(X,Y,rcond=None); print('fvel model coef [fvel, sgn a, sgn a-1, sgn a-2, a, 1]:', np.round(c,4), 'R2', 1-((X@c-Y)**2).mean()/Y.var())
# alternative: target-position model: f_target = 0.04 if a<0 else 0 ; fvel[t+1] = c1*fvel[t] + c2*(f_target - f[t])
X2=np.array([[r[0], (0.04 if r[1]<0 else 0.0)] for r in X]); 
# need f[t]: rebuild
F=[];
for e in range(100):
    for t in range(3,499):
        if G[e,t,0]>0.002 and G[e,t,0]<0.0395: F.append(G[e,t,0])
F=np.array(F); X2[:,1]-=F; c2,_,_,_=lstsq(X2,Y,rcond=None); print('target model coef [fvel, (ftarget-f)]:', np.round(c2,3), 'R2', 1-((X2@c2-Y)**2).mean()/Y.var())
# position integration of finger: f[t+1]-f[t] vs fvel
df=(G[:,1:,0]-G[:,:-1,0]).ravel(); print('finger pos integration ratio vs fvel[t+1]*0.05:', np.round((df*G[:,1:,2].ravel()).sum()/((G[:,1:,2].ravel())**2*0.05).sum(),3), 'vs avg', np.round((df*(G[:,1:,2]+G[:,:-1,2]).ravel()/2).sum()/(((G[:,1:,2]+G[:,:-1,2]).ravel()/2)**2*0.05).sum(),3))
# joint acc filter: acc[t] vs (v[t]-v[t-1])/dt and (v[t+1]-v[t])/dt
V=tr['obs'][:,:,35:42]; ACC=tr['obs'][:,:,42:49]
dvb=(V[:,1:-1]-V[:,:-2])/0.05; dvf=(V[:,2:]-V[:,1:-1])/0.05; acc=ACC[:,1:-1]
Xa=np.stack([dvb[...,0].ravel(), dvf[...,0].ravel()],1); ca,_,_,_=lstsq(Xa, acc[...,0].ravel(), rcond=None); print('acc[t] = %.3f*dv_back + %.3f*dv_fwd'%tuple(ca), 'R2', 1-((Xa@ca-acc[...,0].ravel())**2).mean()/acc[...,0].ravel().var())
```