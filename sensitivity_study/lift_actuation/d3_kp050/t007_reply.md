HYPOTHESIS: The target delays every action by 3 steps (150 ms) and the arm controller is softer (kp about halved, cruise speed ×0.72), so the policy's high-gain joint feedback enters a limit cycle that ruins alignment and gripper timing.

Held cubes are not lost more readily when the gripper is closing, and the width values are comparable. In most target failures no lift ever happens, or it happens late after several misses. Lost grasps in the target often follow runs of negative a7, which is a timing and oscillation issue. I will now quantify the policy's feedback loop. I will fit the local kinematic maps (Δeef, Δquat per Δq) from data, take geometrically consistent finite-difference gains of the raw action with respect to joint position and velocity at recorded approach states, and compute the closed-loop eigenvalues of the identified linear joint model under training (k=0) and target (k=3, softer) conditions. A spectral radius well above 1, with an oscillation period of 15–25 steps in the target, would confirm the mechanism.

```python
W=current_weights()
print({k:v.shape for k,v in W.items()} if isinstance(W,dict) else type(W))
o=tr['obs'].reshape(-1,60); print('g2c = cube-eef?', np.abs(o[:,0:3]-o[:,45:48]-o[:,7:10]).max())
# joint kinematics q(t+1)-q(t) ~ c0 v(t)+ c1 v(t+1)
for nm,D in [('tr',tr),('tg',tg)]:
    q=D['obs'][:,6:80,10:17]; v=D['obs'][:,6:80,31:38]
    dq=(q[:,1:]-q[:,:-1]); X=np.stack([v[:,:-1].ravel(),v[:,1:].ravel()],1); w=np.linalg.lstsq(X,dq.ravel(),rcond=None)[0]; print(nm,'dq=',w, 'resid',np.std(dq.ravel()-X@w),'sd',dq.std())
# joint_acc relation: acc(t) vs v(t), u(t-1) in train; u(t-4) in target
for nm,D,k in [('tr',tr,1),('tg',tg,4)]:
    for j in [0,2,3,4]:
        a=D['obs'][:,8:80,38+j].ravel(); v=D['obs'][:,8:80,31+j].ravel(); u=D['actions'][:,8-k:80-k,j].ravel()
        X=np.stack([v,u,np.ones_like(v)],1); w=np.linalg.lstsq(X,a,rcond=None)[0]; print(nm,j,'acc ~',w,'R2',1-np.var(a-X@w)/np.var(a))
# kinematic map fitted in approach/grasp region from target+train steps
def jac(D,E,t0,t1,fields):
    dq=[];dy=[]
    for e in E:
        o=D['obs'][e]
        dq.append(o[t0+3:t1+3,10:17]-o[t0:t1,10:17]); dy.append(o[t0+3:t1+3][:,fields]-o[t0:t1][:,fields])
    dq=np.concatenate(dq);dy=np.concatenate(dy); B=np.linalg.lstsq(dq,dy,rcond=None)[0]; r=dy-dq@B
    return B.T, 1-(r**2).sum(0)/(dy**2).sum(0)
for (t0,t1) in [(10,40),(40,80),(80,130)]:
    J,R=jac(tg,range(20),t0,t1,[45,46,47,48,49,50,51,52,53,54,55]); print((t0,t1),'R2',R); print(J)
```

```python
print(1)
```