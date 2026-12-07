HYPOTHESIS: the policy latches its gripper command through proprioceptive feedback (finger velocity and width, joint velocity and acceleration as a copy of its own recent actions). The 2-step delay and weaker response in the target break that latch, so a7 chatters (open/close) instead of holding the grasp.

Matching confirms the velocity channel is about 0.5-0.6x in the target for equivalent task states. Rescaling joint_vel by 1.4 lowers the a7 sign disagreement with the intended action from 23% to 14%. The finger-velocity channel is far off, though: slope 0.22 and correlation 0.17 against the matched training steps, and joint_acc is nearly uncorrelated. In ep 9, a7 toggled for 100 steps while training held +1. I will look at the raw finger-velocity and width time series around the first close in training and target, together with a7, to see how the latch signal differs.

```python
import numpy as np
def gtrace(O,A,ep,t0,t1):
    print(" t   a7    width   qpos0   qpos1   qvel0   qvel1")
    for t in range(t0,t1):
        o=O[ep,t]
        print(f"{t:3d} {A[ep,t,7]:+.2f}  {o[60]-o[61]:.4f}  {o[60]:.4f} {o[61]:+.4f} {o[62]:+.4f} {o[63]:+.4f}")
print("TRAIN ep0 (first close ~ t=68?)", fc_tr[0]); gtrace(O_trall,A_trall,0,fc_tr[0]-3,fc_tr[0]+18)
print("TARGET ep0 first close", fc_tg[0]); gtrace(O_tg,A_tg,0,fc_tg[0]-3,fc_tg[0]+18)
# gripper_qvel stats during sustained close
for nm,O,A in [('train',O_trall,A_trall),('target',O_tg,A_tg)]:
    m_=(A[:,:,7]>0.9)
    print(nm,'qvel when a7>0.9: mean',O[:,:,62:64][m_].mean(0).round(4),' std',O[:,:,62:64][m_].std(0).round(4),'  all-steps std',O[:,:,62:64].reshape(-1,2).std(0).round(4))
    print(nm,'a7 sign-flip rate per step', (np.sign(A[:,1:,7])!=np.sign(A[:,:-1,7])).mean().round(3), ' arm action flip rate',(np.sign(A[:,1:,:7])!=np.sign(A[:,:-1,:7])).mean().round(3))
```