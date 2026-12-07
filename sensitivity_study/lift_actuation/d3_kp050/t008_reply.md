HYPOTHESIS: The target delays every action by 3 steps (150 ms) and the arm controller is softer (kp about halved, cruise speed ×0.72), so the policy's high-gain joint feedback enters a limit cycle that ruins alignment and gripper timing.

My previous reply contained a stray second block, so nothing ran. This is the same analysis again. I will verify the g2c convention, the velocity-to-position relation and the joint_acc relation. I will also fit the local kinematic maps (Δeef, Δquat per Δq) that I need for geometrically consistent policy gains. Good R² for these maps means a predictor of future poses can be expressed linearly in the joint velocities. If joint_acc carries u(t−4), it can also add lag information to the predictor.

```python
W=current_weights()
o=tr['obs'].reshape(-1,60); print('g2c = cube-eef?', np.abs(o[:,0:3]-o[:,45:48]-o[:,7:10]).max())
for nm,D in [('tr',tr),('tg',tg)]:
    q=D['obs'][:,6:80,10:17]; v=D['obs'][:,6:80,31:38]
    dq=(q[:,1:]-q[:,:-1]); X=np.stack([v[:,:-1].ravel(),v[:,1:].ravel()],1); w=np.linalg.lstsq(X,dq.ravel(),rcond=None)[0]; print(nm,'dq=',w, 'resid',np.std(dq.ravel()-X@w),'sd',dq.std())
for nm,D,k in [('tr',tr,1),('tg',tg,4)]:
    for j in [0,2,3,4]:
        a=D['obs'][:,8:80,38+j].ravel(); v=D['obs'][:,8:80,31+j].ravel(); u=D['actions'][:,8-k:80-k,j].ravel()
        X=np.stack([v,u,np.ones_like(v)],1); w=np.linalg.lstsq(X,a,rcond=None)[0]; print(nm,j,'acc ~',w,'R2',1-np.var(a-X@w)/np.var(a))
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