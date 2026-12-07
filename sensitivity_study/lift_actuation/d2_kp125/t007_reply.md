HYPOTHESIS: a 2-step action delay (plus a ~1.25x stiffer joint controller) turns the policy's high-gain, velocity-sensitive feedback into a limit cycle; the arm wobbles before and during the grasp, pushes the cube or closes early, and the gripper's delayed chatter opens the hand during the lift or hold, so the cube is dropped.

In target failures the cube is moved earlier (t=74–92) than in matched training (94–109), the first close command comes 10–25 steps early, and several episodes lift and later drop the cube with the gripper open or partly open. In training the policy chatters hard after the grasp (action change 0.5–1.3 per step), so its feedback gain is very high. That is tolerable at delay 0 but destabilising at delay 2. I will look at the gripper command statistics and run lengths during the hold, and the dominant oscillation period of each action in the target versus training. I will also compute the local Jacobian of the policy by finite differences per input group in the approach and hold phases. I expect an oscillation period of 2 in training and about 6–10 in the target. If the Jacobian is dominated by velocity/acceleration inputs, the damping path is the problem; if by position, the proportional path is.

```python
def phases(ob):
    d=np.linalg.norm(ob[:,:,7:10],axis=2); z=ob[:,:,2]
    return d,z
def acf(a,kmax=14):
    a=a-a.mean(1,keepdims=True); 
    return np.array([ (a[:,:a.shape[1]-k]*a[:,k:]).mean()/ (a*a).mean() for k in range(kmax+1)])
for t0,t1 in [(0,40),(40,75),(100,200),(200,490)]:
    print('window',t0,t1)
    for j in [0,2,4,5,6,7]:
        print(' joint',j,'acf train',acf(Aa[:,t0:t1,j])[[1,2,3,4,5,6,8,10]],'tgt',acf(At[:,t0:t1,j])[[1,2,3,4,5,6,8,10]])
# gripper during hold (cube>0.835)
def runs(sig):
    out=[];c=0
    for s in sig:
        if s: c+=1
        else:
            if c: out.append(c); c=0
    if c: out.append(c)
    return out
for nm,ob,ac in [('train',tr['obs'],tr['actions']),('target',T,At)]:
    h=ob[:,:,2]>0.835
    print(nm,'hold frac',h.mean(),'a7 open frac in hold',(ac[:,:,7][h]<0).mean(),'mean a7',ac[:,:,7][h].mean())
    rl=sum([runs((ac[e,:,7]<0)&h[e]) for e in range(ob.shape[0])],[])
    print('  open run lengths: mean',np.mean(rl),'p50/90/99/max',np.percentile(rl,[50,90,99,100]))
    g=ob[:,:,56]-ob[:,:,57]
    print('  gripper width in hold pcts',np.percentile(g[h],[1,10,50,90,99]))
# local Jacobian by finite differences at recorded states
def jac(Wt,obs,eps=1e-3):
    sd_=np.sqrt(np.asarray(NORM['obs_var']) + float(NORM['epsilon']))
    n=len(obs); J=np.zeros((n,8,60))
    for k in range(60):
        dp=obs.copy().astype(np.float64); dm=dp.copy(); h=eps*sd_[k]; dp[:,k]+=h; dm[:,k]-=h
        J[:,:,k]=(policy_forward(Wt,dp)[5]-policy_forward(Wt,dm)[5])/(2*h)
    return J
print(NORM.keys() if hasattr(NORM,'keys') else NORM)
sdv=np.sqrt(np.asarray(NORM['obs_var'])+float(NORM['epsilon'])); print('obs sd',sdv)
sel=dict(reach=tr['obs'][:,30:60:10].reshape(-1,60), pregrasp=tr['obs'][:,65:80:5].reshape(-1,60), hold=tr['obs'][:,150:300:50].reshape(-1,60))
for nm,o in sel.items():
    J=jac(weights,o); Jn=J*sdv
    for f,s in OBS_FIELDS.items(): print(nm,f,'rms |J norm|: per output',np.sqrt((Jn[:,:,s]**2).sum(2).mean(0)))
```