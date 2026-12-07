HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing that ends only near/at the bar, so with the raised rim the fingertips reach rim level ~12 steps earlier than in training while the gripper is still over the pot wall, hook on it, and the arm wedges.

The instantaneous-acceleration model fits most joints but not the shoulder (corr 0.17), and the finger lag model explains only 58% of finger motion, so these channels will be approximate in the surrogate. What matters is how much such errors change the policy's actions: I will replace the acceleration channels in recorded observations by each candidate model's prediction (and by the channel mean) and measure the resulting action change, doing the same for the finger channels. If the action change is small compared with the typical action magnitude (~0.5), the surrogate's approach-phase arcs will be reliable enough to compare edits; otherwise I need a better acceleration model before trusting it.

```python
def replace_acc(O, A, model):
    # returns obs copy for t=1..T-1 with acc channels replaced
    Oc = O.copy()
    for r in (0,1):
        vs=F[f'robot{r}_joint_vel']; acs=F[f'robot{r}_joint_acc']; qs=F[f'robot{r}_joint_pos']
        if model=='dvdt':
            Oc[1:,acs] = (O[1:,vs]-O[:-1,vs])/dt
        elif model=='dvdt_scaled':
            Oc[1:,acs] = 0.5*(O[1:,vs]-O[:-1,vs])/dt
        elif model=='inst':
            a=A[:-1,(0 if r==0 else 8):(7 if r==0 else 15)]; qd=O[:-1,qs]+0.05*a
            Oc[1:,acs] = 50*(qd-O[1:,qs]) - kd*O[1:,vs]
        elif model=='mean':
            Oc[:,acs] = NORM['obs_mean'][acs]
        elif model=='zero':
            Oc[:,acs] = 0.0
    return Oc
for model in ['dvdt','dvdt_scaled','inst','mean','zero']:
    d=[]
    for e in range(0,100,4):
        Oc=replace_acc(O_tr[e,:60],A_tr[e,:60],model); d.append(np.abs(act(Oc[1:])-act(O_tr[e,1:60])).mean())
    print(f'acc model {model:12s}: mean |Δaction| {np.mean(d):.3f}')
# finger channels replaced by mean
d=[]
for e in range(0,100,4):
    Oc=O_tr[e,:60].copy()
    for r in (0,1):
        for key in ['gripper_qpos','gripper_qvel']: Oc[:,F[f'robot{r}_{key}']]=NORM['obs_mean'][F[f'robot{r}_{key}']]
    d.append(np.abs(act(Oc)-act(O_tr[e,:60])).mean())
print('finger channels -> mean: mean |Δaction|', np.mean(d))
# fit per-joint scale beta for acc = beta * dv/dt
for r in (0,1):
    vs=F[f'robot{r}_joint_vel']; acs=F[f'robot{r}_joint_acc']
    dv=((O_tr[:,1:60,vs]-O_tr[:,:59,vs])/dt).reshape(-1,7); ac=O_tr[:,1:60,acs].reshape(-1,7)
    beta=(dv*ac).sum(0)/(dv*dv).sum(0); r2=1-((ac-dv*beta)**2).sum(0)/((ac-ac.mean(0))**2).sum(0)
    print(f'robot{r} beta per joint', np.round(beta,2), 'R2', np.round(r2,2))
```