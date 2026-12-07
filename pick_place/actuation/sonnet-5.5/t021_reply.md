HYPOTHESIS: the policy's dynamic-channel feedback is strong at individual states, but its mean Jacobian is much smaller because the signs differ across states and saturation zeroes the gain. The slow limit cycle exists in the target only because the local loop gain over the delayed plant exceeds 1 at the relevant states.

For target ep 3, joint 0, the pre-clip output with the dynamic channels removed is a calm drive of about -0.4, while with them it swings between -2.5 and +1.5. So the dynamic channels dominate and generate the oscillation. The mean Jacobian predicted stability, so the local gains must be higher in the active states. I will compute the local pre-clip Jacobians (finite differences, counterfactual passes) at recorded target states along the oscillating window t=30-60 of ep 3, build the 7-joint loop with the target plant (delay 2) and with the training plant (delay 0), and check the spectral radius at each step. If it exceeds 1 for the target and stays below 1 for training at the same states, that identifies the instability. I will also check how scaling the feedback by s changes it.

```python
import numpy as np
def local_jac(Wd, o, cols, eps):
    J=np.zeros((8,len(cols)))
    for k,c in enumerate(cols):
        Op=o.copy(); Om=o.copy(); Op[c]+=eps; Om[c]-=eps
        fp=policy_forward(Wd,Op[None])[5][0]; fm=policy_forward(Wd,Om[None])[5][0]   # pre-clip outputs
        J[:,k]=(fp-fm)/(2*eps)
    return J
def sr(Jv7,Ja7,plant): 
    al,be,d=plant; return rho(loop_matrix(Jv7,Ja7,al,be,d))
P_tr=(0.479,1.489,0); P_tg=(0.625,0.767,2)
print('ep3 target states: local spectral radius with train plant(d0) / target plant(d2); scaled s=0.5, 0.3 on target plant')
rows=[]
for t in range(30,62,2):
    o=O_tg[3,t]
    Jv_l=local_jac(W,o,list(range(35,42)),0.01)[:7]; Ja_l=local_jac(W,o,list(range(42,49)),0.1)[:7]
    r0=sr(Jv_l,Ja_l,P_tr)[0]; r1=sr(Jv_l,Ja_l,P_tg)[0]; r2=sr(0.5*Jv_l,0.5*Ja_l,P_tg)[0]; r3=sr(0.3*Jv_l,0.3*Ja_l,P_tg)[0]
    rows.append((r0,r1,r2,r3))
    print(f't={t}: train plant {r0:.2f}  target plant {r1:.2f}  s=.5 {r2:.2f}  s=.3 {r3:.2f}   |Jv|max {np.abs(Jv_l).max():.1f} |Ja|max {np.abs(Ja_l).max():.2f}')
rows=np.array(rows); print('mean over these steps',rows.mean(0).round(2))
```