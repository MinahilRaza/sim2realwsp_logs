HYPOTHESIS: the target environment applies actions with a delay of about 2 control steps (plus possibly a different arm gain), so every motion the policy commands arrives 100 ms late and the closed loop around the handle becomes sluggish or stalls.

In target episode 2 the handle turns much more slowly (0.10 rad at t=90 against 0.51 in training) and the policy ends up stalled at handle 1.09 rad with the arm at rest in a different relative pose. To get the controller structure exactly, I'll build an exact one-step model of the arm. For each joint the controller is q'' = kp(goal − q) − kd q' with kp=50, critically damped, and the goal reset each step to q_t + 0.05a. I'll check it on training data (expect near-perfect prediction), and then test on the target which delay and which gain or scale reproduces the motion, using only free-space steps (t<40).

```python
def step_model(q_dq_v, delta, kp=50.0, dt=0.05):
    """closed-form critically damped step: returns dq over dt given v0 and goal offset delta (goal = q0+delta)."""
    w = np.sqrt(kp)
    x0 = -delta; v0 = q_dq_v
    x1 = (x0 + (v0 + w*x0)*dt)*np.exp(-w*dt)
    return x1 - x0
def v_next(v0, delta, kp=50.0, dt=0.05):
    w=np.sqrt(kp); x0=-delta
    return ((v0+w*x0) - w*(x0+(v0+w*x0)*dt))*np.exp(-w*dt)
def eval_model(O, A, delay, scale=1.0, kp=50.0, T0=0, T1=40, joints=range(7)):
    q = O[:,:,jp]; v = O[:,:,jv]
    out={}
    for j in joints:
        pred=[]; obs=[]
        for t in range(T0,T1):
            if t-delay>=0: u = A[:,t-delay,j]*0.05*scale
            else: u = np.zeros(A.shape[0])
            pred.append(step_model(v[:,t,j], u, kp)); obs.append(q[:,t+1,j]-q[:,t,j])
        pred=np.concatenate(pred); obs=np.concatenate(obs)
        ss=((obs-obs.mean())**2).sum()
        out[j]=(1-((obs-pred)**2).sum()/ss, (pred*obs).sum()/(pred*pred).sum())
    return out
print('TRAIN delay0 (R2, best-scale):'); 
for j,(r2,s) in eval_model(O_tr,A_tr,0).items(): print(j, round(r2,4), round(s,3))
for d in [0,1,2,3]:
    res = eval_model(O_tg,A_tg,d)
    print('TARGET delay',d, ' R2:', [round(res[j][0],3) for j in range(7)], ' scale:', [round(res[j][1],2) for j in range(7)])
```