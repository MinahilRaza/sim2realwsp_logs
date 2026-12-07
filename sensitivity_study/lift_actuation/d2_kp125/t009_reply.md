HYPOTHESIS: a 2-step action delay plus a ~1.25x stiffer joint controller turns the policy's high-gain feedback loop into slow period 8–11 limit cycles that spoil the approach, the grasp timing and the hold.

Both response models now fit almost exactly. An important finding is that the action that has just acted can be read off the observations: in the target a(t−3) = 6.15·v + 0.28·acc with R² = 0.986–0.9999 on every excited joint (in training a(t−1) = 6.8·v + 0.36·acc). The network can therefore anticipate from its existing inputs, and predicting the state at t+2 is feasible in W0. For accurate geometry maps I will check the remembered Panda DH forward kinematics against the recorded eef_pos (an assumption until verified). Then I will compute the total loop gains K_q, K_v, K_a on smoothed states and the closed-loop eigenvalues at delay 0 (training model) and at delay 2 (target model). This should reproduce period about 2 in training and about 8–11 in the target.

```python
def dh(a,d,al,th):
    c,s=np.cos(th),np.sin(th); n=len(th); A=np.zeros((n,4,4)); ca,sa=np.cos(al),np.sin(al)
    A[:,0,0]=c;A[:,0,1]=-s;A[:,0,3]=a;A[:,1,0]=s*ca;A[:,1,1]=c*ca;A[:,1,2]=-sa;A[:,1,3]=-sa*d
    A[:,2,0]=s*sa;A[:,2,1]=c*sa;A[:,2,2]=ca;A[:,2,3]=ca*d;A[:,3,3]=1; return A
DH=[(0,.333,0),(0,0,-np.pi/2),(0,.316,np.pi/2),(.0825,0,np.pi/2),(-.0825,.384,-np.pi/2),(0,0,np.pi/2),(.088,.107,np.pi/2)]
def fk(q):
    Tm=np.tile(np.eye(4),(len(q),1,1))
    for j in range(7): Tm=Tm@dh(DH[j][0],DH[j][1],DH[j][2],q[:,j])
    return Tm
qs=tr['obs'][:,::7,10:17].reshape(-1,7).astype(float); ps=tr['obs'][:,::7,45:48].reshape(-1,3)
F=fk(qs)
# base offset + tool offset by linear regression (data model, checks the remembered DH)
n=len(qs); X=np.concatenate([F[:,:3,:3],np.tile(np.eye(3),(n,1,1))],2).reshape(-1,6); y=(ps-F[:,:3,3]).ravel()
b,_,_,_=np.linalg.lstsq(X,y,rcond=None); print('tool offset',b[:3],'base',b[3:],'rms err m',np.sqrt(((y-X@b)**2).mean()))
from scipy.spatial.transform import Rotation as Ro
Q=tr['obs'][:,::7,48:52].reshape(-1,4); Qs=tr['obs'][:,::7,52:56].reshape(-1,4)
RF=Ro.from_matrix(F[:,:3,:3])
def relrot(Qm): 
    R=RF.inv()*Ro.from_quat(Qm); m=R.mean(); return m,(m.inv()*R).magnitude().max()
mq,e1=relrot(Q); ms,e2=relrot(Qs); print('eef_quat fixed offset',mq.as_euler('xyz',degrees=True),'max dev rad',e1,'| site',ms.as_euler('xyz',degrees=True),e2)
signQ=np.sign((((RF*mq).as_quat()*Q).sum(1))); signS=np.sign((((RF*ms).as_quat()*Qs).sum(1))); print('quat sign consistency',signQ.mean(),signS.mean())
out0=policy_forward(weights,O[:,70])[5]; print('raw out sample',out0[:3])
allout=policy_forward(weights,tr['obs'].reshape(-1,60))[5]; print('raw |out| pcts 50/90/99',np.percentile(np.abs(allout),[50,90,99],axis=0)); print('frac |out|>1',(np.abs(allout)>1).mean(0),'clip_obs',NORM['clip_obs'])
```