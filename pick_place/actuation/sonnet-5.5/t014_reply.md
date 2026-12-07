HYPOTHESIS: the policy's gripper decisions are disturbed by input channels whose statistics differ in the target (joint_vel, joint_acc, gripper_qvel), because the arm and gripper respond 2 steps late and, for the arm, more weakly.

In the target the gripper physics is the same as in training but 2 steps late, and the finger-velocity trace around the first close shows an a7 chatter with a 3-step period. That looks like feedback through a delayed loop. To find which input groups carry the harmful shift, I will use the matched (target obs, training obs) pairs: replace one group of the target observation with the matched training value and see how much of the action discrepancy disappears. This is a counterfactual forward-pass attribution, not gradients. Groups whose swap removes most of the a7 and arm discrepancy are the ones the policy misreads.

```python
import numpy as np
Aint = policy_act(W,Tr)   # intended actions at matched training states
base = policy_act(W,Tt)
print('baseline discrepancy: arm',np.abs(base[:,:7]-Aint[:,:7]).mean().round(3),' a7',np.abs(base[:,7]-Aint[:,7]).mean().round(3),' a7 sign dis',((base[:,7]>0)!=(Aint[:,7]>0)).mean().round(3))
rows=[]
for g,s in sl.items():
    X=Tt.copy(); X[:,s]=Tr[:,s]
    A=policy_act(W,X)
    rows.append((g,np.abs(A[:,:7]-Aint[:,:7]).mean(),np.abs(A[:,7]-Aint[:,7]).mean(),((A[:,7]>0)!=(Aint[:,7]>0)).mean()))
    print(f"swap {g:16s} arm {rows[-1][1]:.3f}  a7 {rows[-1][2]:.3f}  a7 sign dis {rows[-1][3]:.3f}")
# combos
combos={'vel+acc':['joint_vel','joint_acc'],'vel+acc+gripper_qvel':['joint_vel','joint_acc','gripper_qvel'],
        'vel+acc+gripper_qvel+gripper_qpos':['joint_vel','joint_acc','gripper_qvel','gripper_qpos'],
        'all dynamic + gripper':['joint_vel','joint_acc','gripper_qvel','gripper_qpos','milk_to_eef_pos','milk_to_eef_quat']}
for nm,gs in combos.items():
    X=Tt.copy()
    for g in gs: X[:,sl[g]]=Tr[:,sl[g]]
    A=policy_act(W,X)
    print(f"swap {nm:40s} arm {np.abs(A[:,:7]-Aint[:,:7]).mean():.3f}  a7 {np.abs(A[:,7]-Aint[:,7]).mean():.3f}  a7 sign dis {((A[:,7]>0)!=(Aint[:,7]>0)).mean():.3f}")
```