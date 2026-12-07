HYPOTHESIS: The target adds a pure, constant 3-step (0.15 s) delay to every action channel, and the policy's closed-loop feedback gain, tolerable at zero delay, gives a sustained limit cycle that shakes the grasp loose or prevents it.

The analytic impedance model (kp 50, critically damped) predicts training at d=0 with rms 0.001-0.004, and it predicts all 20 target episodes best at d=3. Early residuals are comparable in both environments, so I see no second dynamics change. Joint speed after step 150 is 2.5 times higher in the target (0.22 against 0.085 rad/s), which fits a limit cycle. Next I will build the forward kinematics, checked against the data. Then I will compute the network's total feedback gains on q, v and acc at recorded states by finite differences, and the delayed linear loop's eigenvalues at d=0 and d=3. If the hypothesis is right, the d=3 loop should be unstable at oscillation frequencies seen in the target data.

```python
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
# what is joint_acc?
acc_mod = lambda o,a,d: 50*(o[:,10:-1,JP]+0.05*np.clip(a[:,10-d:499-d,:7],-1,1)-o[:,11:,JP])-2*w*o[:,11:,JV]
m=acc_mod(oT,aT,0); fd=(oT[:,11:,JV]-oT[:,10:-1,JV])/dt
print('acc obs vs end-model rms',np.sqrt(((oT[:,11:,JA]-m)[:,:60]**2).mean((0,1))),' vs fd',np.sqrt(((oT[:,11:,JA]-fd)[:,:60]**2).mean((0,1))),'std',oT[:,:60,JA].std((0,1)))
# Panda FK (remembered DH, checked on data)
DH=[(0,.333,0),(0,0,-np.pi/2),(0,.316,np.pi/2),(.0825,0,np.pi/2),(-.0825,.384,-np.pi/2),(0,0,np.pi/2),(.088,0,np.pi/2)]
def fk(q):
    q=np.atleast_2d(q);n=len(q);Rm=np.tile(np.eye(3),(n,1,1));p=np.zeros((n,3))
    for i,(a,d,al) in enumerate(DH):
        ca,sa=np.cos(al),np.sin(al);c,s=np.cos(q[:,i]),np.sin(q[:,i])
        A=np.zeros((n,3,3));A[:,0,0]=c;A[:,0,1]=-s;A[:,1,0]=s*ca;A[:,1,1]=c*ca;A[:,1,2]=-sa;A[:,2,0]=s*sa;A[:,2,1]=c*sa;A[:,2,2]=ca
        t=np.array([a,-sa*d,ca*d]);p=p+np.einsum('nij,j->ni',Rm,t);Rm=Rm@A
    return p,Rm
Q=T['obs'][:, ::25, JP].reshape(-1,7);P=T['obs'][:, ::25, 45:48].reshape(-1,3);QT=T['obs'][:, ::25, 52:56].reshape(-1,4);QE=T['obs'][:, ::25, 48:52].reshape(-1,4)
p,Rm=fk(Q)
f=lambda th:(p+np.einsum('nij,j->ni',Rm,th[3:6])+th[:3]-P).ravel()
sol=least_squares(f,[-.56,0,.9,0,0,.2]);BASE,TOOL=sol.x[:3],sol.x[3:6];print('base',BASE,'tool',TOOL,'rms',np.sqrt((sol.fun**2).mean()))
for nm,qq in [('eef_quat',QE),('site',QT)]:
    rel=R.from_matrix(Rm).inv()*R.from_quat(qq); m=rel.mean(); print(nm,'fixed offset angle spread(deg)',np.degrees((m.inv()*rel).magnitude()).max(),'offset quat',m.as_quat())
OFF={'eef':(R.from_matrix(Rm).inv()*R.from_quat(QE)).mean(),'site':(R.from_matrix(Rm).inv()*R.from_quat(QT)).mean()}
print('g2c = cube - eef ? ',np.abs(T['obs'][:,:,7:10]-(T['obs'][:,:,0:3]-T['obs'][:,:,45:48])).max(), np.abs(T['obs'][:,:,7:10]+(T['obs'][:,:,0:3]-T['obs'][:,:,45:48])).max())
W0=current_weights()
x,_,_,_,_,out=policy_forward(W0,T['obs'].reshape(-1,60)); print('out preclip abs pct train',np.percentile(np.abs(out),[25,50,75,95],axis=0))
x2,_,_,_,_,out2=policy_forward(W0,G['obs'].reshape(-1,60)); print('target',np.percentile(np.abs(out2),[25,50,75,95],axis=0))
```