HYPOTHESIS: The target's 2-step action latency (plus a half-stiffness servo) destabilizes the policy's fast internal feedback loops. In training these loops run high-gain on joint velocity and acceleration and produce harmless period-2 chatter. In the target they turn into a slow ~8-step oscillation of the arm and gripper commands, which disrupts the turn and keeps the gripper from closing.

The action spectra changed qualitatively. In training, action differences alternate sign every step (lag-1 autocorrelation −0.5 to −0.8, period-2 chatter from a fast high-gain loop). In the target the lag-1 correlation is about zero, there is strong negative correlation at lags 3–5 and positive at lag 7–8, in joints 0, 5 and the gripper. That is a period-~8 oscillation, exactly what a loop with a 2-step delay produces (critical period ≈ 4×delay). So the latency matters more than its small static action error suggested: it changes the closed-loop dynamics. To analyse this properly and test fixes offline, I'll build a linearized closed-loop model from (a) the policy's own input-output Jacobian at recorded states and (b) the identified joint servo. First I'll check two things: that the observed joint_acc equals the servo acceleration at the end of the step (kp·(goal−q) − kd·v, with goal = q_t + 0.05·u), and the raw-unit diagonal sensitivities ∂a_j/∂v_j and ∂a_j/∂acc_j. Large negative acc/vel gains would identify the fast loop.

```python
# 1) check joint_acc obs vs servo formula at end of step, train (u=a_t, kp~50,kd~14.14) and target (u=a_{t-2}, kp 25, kd 10)
def acc_check(D,d,kp,kd,t0=8,t1=60):
    O=D['obs'][:20]; U=shift(D['actions'][:20],d)
    out=[]
    for j in [0,1,4,5]:
        q0=O[:,t0:t1,14+j]; q1=O[:,t0+1:t1+1,14+j]; v1=O[:,t0+1:t1+1,35+j]; acc1=O[:,t0+1:t1+1,42+j]; u=U[:,t0:t1,j]
        pred=kp*(q0+0.05*u-q1)-kd*v1
        c=np.polyfit(pred.ravel(),acc1.ravel(),1); r=np.corrcoef(pred.ravel(),acc1.ravel())[0,1]
        out.append((j,c.round(3),round(r,3)))
    return out
print('train',acc_check(tr,0,50,14.14))
print('target',acc_check(tg,2,25,10))
# 2) raw-unit diagonal sensitivities on train turn & reach states
def jac_raw(X, idx_in, W=None, eps=None):
    W=W or current_weights()
    base=policy_forward(W,X)[5]
    s=np.sqrt(NORM['obs_var']+NORM['epsilon'])
    eps = eps if eps is not None else 0.05*s[idx_in]
    Xp=X.copy(); Xp[:,idx_in]+=eps
    return (policy_forward(W,Xp)[5]-base)/eps
for ph in ['reach','turn','pull']:
    X=Otr[:,:-2][pm[ph]]; X=X[rng.choice(len(X),min(2000,len(X)),replace=False)]
    dv=np.array([jac_raw(X,35+j)[:,j].mean() for j in range(7)]); da=np.array([jac_raw(X,42+j)[:,j].mean() for j in range(7)])
    print(ph,'da_j/dv_j',dv.round(3),' da_j/dacc_j',da.round(4))
print('obs std vel',np.sqrt(NORM['obs_var'][35:42]).round(3),' acc',np.sqrt(NORM['obs_var'][42:49]).round(3), 'clip',NORM['clip_obs'])
```