HYPOTHESIS: The target's 2-step action latency (plus a half-stiffness servo, kp≈25) destabilizes the policy's strong joint-velocity damping feedback (∂a_j/∂v_j ≈ −2.4 to −8 per rad/s). In training that loop is fast and well damped (period-2 chatter); with the delay it becomes a lightly damped or unstable ~8-step oscillation, which spoils the handle turn and the gripper.

The policy applies strong negative velocity feedback on its own joints: −3.6 (j0), −3.8 (j3), −8.1 (j4), −5.7 (j6) in the turn phase. With the training servo (v_{t+1} ≈ 0.45·v_t + 0.088·a_t) that gives a closed-loop velocity eigenvalue near −0.25…+0.14, i.e. the alternating chatter seen in training. With the target servo and a 2-step delay the same gain feeds back stale velocity, a recipe for a period-~8 oscillation. The joint_acc observation only roughly matches an ideal servo formula (r 0.3–0.9), so I'll treat acc empirically. To test this rigorously and to evaluate fixes offline, I'll build a linearized closed-loop model. The policy's 8×(q,v,acc) Jacobian comes from finite differences at recorded turn-phase states, with q perturbations propagated consistently to cos/sin and to eef pose through kinematic Jacobians estimated from the data. The plant is the identified per-joint servo with delay. This step estimates the kinematic Jacobians (eef position and both quaternions vs joint displacement) and an empirical joint_acc model for both environments.

```python
from numpy.linalg import lstsq
def kin_jac(D,eps_idx,phase,fields):
    O=D['obs'][eps_idx]; m=phase_mask(O)[phase][:,:-1]
    dq=(O[:,1:,14:21]-O[:,:-1,14:21])[m]
    out={}
    for f in fields:
        sl=OBS_FIELDS[f]; dy=(O[:,1:,sl]-O[:,:-1,sl])[m]
        Jf,_,_,_=lstsq(dq,dy,rcond=None); pred=dq@Jf
        r2=1-((dy-pred)**2).sum(0)/((dy-dy.mean(0))**2).sum(0)
        out[f]=(Jf.T, r2.round(3))
    return out
okeps=[e for e in range(100) if tr['success'][e]]
KJ={ph: kin_jac(tr,okeps,ph,['eef_pos','eef_quat','eef_quat_site']) for ph in ['reach','turn']}
for ph in KJ:
    for f,(Jf,r2) in KJ[ph].items(): print(ph,f,'r2',r2)
print('J_eefpos turn\n',KJ['turn']['eef_pos'][0].round(3))
# empirical acc model: acc_{t+1} = alpha*(q_t+0.05u-q_{t+1}) + beta*v_{t+1} + gamma*v_t
def acc_model(D,d,t0=8,t1=60):
    O=D['obs'][:20]; U=shift(D['actions'][:20],d); res={}
    for j in range(7):
        y=O[:,t0+1:t1+1,42+j].ravel()
        X=np.stack([(O[:,t0:t1,14+j]+0.05*U[:,t0:t1,j]-O[:,t0+1:t1+1,14+j]).ravel(), O[:,t0+1:t1+1,35+j].ravel(), O[:,t0:t1,35+j].ravel()],1)
        c,_,_,_=lstsq(X,y,rcond=None); r2=1-((y-X@c)**2).sum()/((y-y.mean())**2).sum()
        res[j]=np.r_[c,r2].round(3)
    return pd.DataFrame(res,index=['k_e','k_v1','k_v0','r2']).T
print('train acc model'); print(acc_model(tr,0)); print('target acc model'); print(acc_model(tg,2))
```