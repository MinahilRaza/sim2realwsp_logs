HYPOTHESIS: the target applies the policy's actions with a delay of about one control step, so the arm and the gripper respond to the previous action instead of the current one.

Two observations point this way. First, the two environments are identical to 2.5e-8 at t ≤ 1 and diverge only at t=2, which is what a one-step action delay would produce when the buffer starts out filled with the first action (steps 0→1 use a₀ in both cases, step 1→2 uses a₀ instead of a₁). A change in gripper kp, damping or mass would already show up at t=1. Second, the free-space arm response to the commanded step is consistently 1–4% lower in the target for every joint, and the finger step response fits somewhat worse in the target (R² 0.955 vs 0.972). A delay also explains why a7, which is sign-based and flips often, produces different hovering and timing in the target. The direct test is a regression with both a_t and a_{t−1} (and the delayed integrator for the fingers): if the target's weight moves onto the lagged action while training's stays on the current one, that confirms a delay.

```python
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
# --- arm: v_{t+1} = c_v v_t + c0*cmd_t + c1*cmd_{t-1} + c2*cmd_{t-2} + c_q*(q_t-q_0)   (free space, t=2..30)
def arx_lag(O,A,T0=2,T1=30,nl=3):
    q=O[:,:,F['joint_pos']]; v=O[:,:,F['joint_vel']]; out=[]
    for j in range(7):
        y=v[:,T0+1:T1+1,j].ravel()
        cols=[v[:,T0:T1,j].ravel()]
        for L in range(nl): cols.append((0.05*np.clip(A[:,T0-L:T1-L,j],-1,1)).ravel())
        cols.append((q[:,T0:T1,j]-q[:,[0],j]).ravel())
        M=np.c_[tuple(cols)]
        c,_,_,_=np.linalg.lstsq(M,y,rcond=None); out.append(c)
    return np.array(out)
for nm,O,A in [('train100',tr['obs'],tr['actions']),('train20',O_tr,A_tr),('target',O_tg,A_tg)]:
    c=arx_lag(O,A); print(nm,'[c_v, c_cmd_t, c_cmd_t-1, c_cmd_t-2, c_q] per joint'); print(c)
    print('   sum of cmd coefs per joint', c[:,1:4].sum(1).round(3), ' share on lag>=1:', (c[:,2:4].sum(1)/c[:,1:4].sum(1)).round(3))
# --- fingers: delayed integrator
def integ_d(A,delay,speed=0.2):
    c=np.zeros(A.shape[:2]); cur=np.zeros(A.shape[0])
    for t in range(A.shape[1]):
        s=np.sign(A[:,t-delay,7]) if t-delay>=0 else np.sign(A[:,0,7])   # buffer pre-filled with first action
        cur=np.clip(cur+speed*s,-1,1); c[:,t]=cur
    return c
for nm,O,A in [('train100',tr['obs'],tr['actions']),('target',O_tg,A_tg)]:
    gq=O[:,:,F['gripper_qpos']]; gv=O[:,:,F['gripper_qvel']]
    for d in [0,1,2]:
        cf=integ_d(A,d); r2=[]
        for f,(lo,hi,sgn) in enumerate([(0.0,0.04,-1),(-0.04,0.0,+1)]):
            tgt=0.5*(lo+hi)+0.5*(hi-lo)*sgn*cf; q=gq[:,:,f]
            T=45; y=(q[:,1:T+1]-q[:,:T]).ravel(); x=(tgt[:,:T]-q[:,:T]).ravel(); xv=gv[:,:T,f].ravel()
            M=np.c_[x,xv]; c,_,_,_=np.linalg.lstsq(M,y,rcond=None); rr=y-M@c
            r2.append((c[0],c[1],1-rr.var()/y.var(), rr.std()))
        print(nm,'delay',d,' f0 k=%.3f d=%.3f R2=%.4f sd=%.5f | f1 k=%.3f d=%.3f R2=%.4f sd=%.5f'%(*r2[0],*r2[1]))
```