HYPOTHESIS: the target environment delays action execution by 2 control steps. It may also change the actuation gain, since the fitted action gain is only about 0.55 of the training one even after the shift.

In the ARX fit the action weights sit at lags 0 and 2 in training. In the target the same pattern appears shifted by two steps, at lags 2 and 4, and scaled by about 0.55. The target autoregressive coefficients also changed (1.47 and -0.51 against 1.25 and -0.28). The ARX parameterisation is confounded, though. I will fit a cleaner state-space model of the controller, with state (v_t, dq_t) driven by u_t = a[t-k], and compare residuals across k. This should separate a pure delay from a gain change or a slower response. I will also look at the gripper to see whether it is delayed the same way.

```python
import numpy as np
def ss_fit(O, A, k, t0=6, T1=490, joints=range(7)):
    q = O[:,:,sl['joint_pos']]; v = O[:,:,sl['joint_vel']]
    out=[]
    for j in joints:
        t = np.arange(t0, T1)
        u = 0.05*A[:,t-k,j].ravel()
        vt = v[:,t,j].ravel(); vn = v[:,t+1,j].ravel(); dq = (q[:,t+1,j]-q[:,t,j]).ravel()
        X = np.stack([vt,u],1)
        cv,*_ = np.linalg.lstsq(X,vn,rcond=None); rv = vn - X@cv
        cq,*_ = np.linalg.lstsq(X,dq,rcond=None); rq = dq - X@cq
        out.append((cv,cq,rv.std(),rq.std()))
    return out
print("train, k=0:")
o=ss_fit(O_trall,A_trall,0)
print(' v_next = a*v + b*u: ', np.round(np.mean([x[0] for x in o],0),3), ' dq = c*v + d*u:',np.round(np.mean([x[1] for x in o],0),4),' resid std v,dq', np.round(np.mean([x[2] for x in o]),4), np.round(np.mean([x[3] for x in o]),5))
for k in range(0,5):
    o=ss_fit(O_tg,A_tg,k)
    print(f"target k={k}: v_next coefs",np.round(np.mean([x[0] for x in o],0),3),' dq coefs',np.round(np.mean([x[1] for x in o],0),4),' resid std v,dq',np.round(np.mean([x[2] for x in o]),4),np.round(np.mean([x[3] for x in o]),5))
# Check: velocity units; v relation to dq: dq ~ c*v
# gripper behaviour
g_tr = O_trall[:20,:,60:62]; g_tg=O_tg[:,:,60:62]
for i in [0,3]:
    print('ep',i,'train grip qpos', np.round(g_tr[i,:12,0],4), 'a7', np.round(A_trall[i,:12,7],2))
    print('ep',i,'targ  grip qpos', np.round(g_tg[i,:12,0],4), 'a7', np.round(A_tg[i,:12,7],2))
```