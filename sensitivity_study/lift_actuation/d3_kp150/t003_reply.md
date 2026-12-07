HYPOTHESIS: The target environment applies each action about 3 control steps (150 ms) late to both the arm and gripper, and the joint response appears about 1.4 times stronger than in training, so the policy's feedback loop oscillates and loses the cube.

In the target, nothing moves until t=4, and at t=4 the state looks like the training state at t=1, for both arm joints and fingers. The displacement and velocity of that first response are about 1.4 times the training values (joint 2: 0.0037 against 0.0026 rad). The training value agrees with a decoupled critically damped kp=50 model (remembered physics: predicted 0.0025 rad and 0.0878 rad/s for a=1, matching the data). Joint velocities in the target are also 2-4 times larger, which fits a delayed-loop oscillation. I now identify the plant by regressing free-space motion v[t+1] = A v[t] + B a[t-d] per joint, for every lag d, in both environments and per episode, to separate delay, stiffness and action scale and to see whether the delay is constant. This would be refuted if the best lag varies between episodes or if A and B at d=0 fit best in the target.

```python
def reg(d,eps,tmin,tmax,lag,j,perep=False):
    Xs=[];Ys=[]
    for i in eps:
        o=d['obs'][i].astype(float); a=d['actions'][i].astype(float)
        v=o[:,F['joint_vel']][:,j]
        t=np.arange(max(tmin,lag),tmax)
        Xs.append(np.c_[v[t],a[t-lag,j],np.ones(len(t))]); Ys.append(v[t+1])
    X=np.concatenate(Xs);Y=np.concatenate(Ys)
    c,_,_,_=np.linalg.lstsq(X,Y,rcond=None); r=Y-X@c
    return c,1-r.var()/Y.var()
for n,d,eps in (('train',tr,range(100)),('target',te,range(20))):
    print(n)
    for lag in range(0,7):
        res=[reg(d,eps,0,60,lag,j) for j in range(7)]
        print(' lag',lag,'R2',np.round([r[1] for r in res],3))
    best=0 if n=='train' else 3
    for lag in (best,):
        print('  A',np.array([reg(d,eps,0,60,lag,j)[0] for j in range(7)]).T)
# theory
for kp in (50,60,70,75,80,100):
    w=np.sqrt(kp);e=np.exp(-w*.05);print('kp',kp,'A',(1-w*.05)*e,'B',.05*kp*.05*e)
# multi-lag regression in target to see weights over lags
def multilag(d,eps,tmin,tmax,j,L=7):
    Xs=[];Ys=[]
    for i in eps:
        v=d['obs'][i][:,F['joint_vel']][:,j].astype(float); a=d['actions'][i][:,j].astype(float)
        t=np.arange(max(tmin,L),tmax); Xs.append(np.c_[v[t],np.stack([a[t-l] for l in range(L)],1)]);Ys.append(v[t+1])
    return np.linalg.lstsq(np.concatenate(Xs),np.concatenate(Ys),rcond=None)[0]
for j in range(7): print('target j',j,'v, a[t-0..6]',multilag(te,range(20),7,70,j))
for j in range(7): print('train j',j,multilag(tr,range(100),7,70,j))
# per-episode best lag (whole episode)
print('per-episode best lag target:',[int(np.argmax([np.mean([reg(te,[i],0,499,l,j)[1] for j in (0,1,3,5)]) for l in range(7)])) for i in range(20)])
print('per-ep B (j1,j3) lag3', np.array([[reg(te,[i],3,80,3,j)[0][1] for j in (0,1,3,5)] for i in range(20)]))
```