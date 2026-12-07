HYPOTHESIS: the target changes the physics rather than the observations or actions. Observations and recorded actions are exactly consistent with the policy in both environments, so the change is a dynamics parameter (arm, gripper, door or handle) and the policy then fails because the result of its actions is different.

Recorded actions equal policy_act(original weights, obs) exactly (slope 1.000, max error 0), so there is no action noise or scaling at the policy interface. The observation channels are also self-consistent in both environments (velocity against finite differences with slope ≈0.99, handle_to_eef equal to handle_pos − eef_pos, sin and cos exact). The difference therefore sits inside the simulation. Since identical initial states give nonzero differences already around t=2–3, while the arm is still in free space, I'll test whether arm dynamics differ. I'll fit a small linear model of the free-space motion (t ≤ 25) per joint, regressing the next joint velocity on the current velocity, the commanded step and the joint position, in each environment, and compare coefficients. I'll also print the signed early differences per joint. A consistent sign or coefficient shift points to a controller or mass change. No difference points to the door or handle contact phase.

```python
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
q_tr=O_tr[:,:,F['joint_pos']]; q_tg=O_tg[:,:,F['joint_pos']]
v_tr=O_tr[:,:,F['joint_vel']]; v_tg=O_tg[:,:,F['joint_vel']]
a_tr_=O_tr[:,:,F['joint_acc']]; a_tg_=O_tg[:,:,F['joint_acc']]
print('signed diff target-train, mean over eps')
for t in [1,2,3,4,5,8,12,20]:
    print(t,'dq',(q_tg[:,t]-q_tr[:,t]).mean(0)*1e3,'| dv',(v_tg[:,t]-v_tr[:,t]).mean(0)*1e3,'| |dq| max over eps',np.abs(q_tg[:,t]-q_tr[:,t]).max()*1e3)
print('are early trajectories exactly equal? t<=1 max |diff|:', np.abs(O_tg[:,:2]-O_tr[:,:2]).max(), ' t=2:', np.abs(O_tg[:,2]-O_tr[:,2]).max(axis=0)[:49].max())
# ARX fit in free space: v_{t+1} = c1 v_t + c2 cmd_t + c3 (q-q0)  per joint
def arx(q,v,A,T=25):
    out=[]
    for j in range(7):
        y=v[:,1:T+1,j].ravel(); x1=v[:,:T,j].ravel(); x2=(0.05*np.clip(A[:,:T,j],-1,1)).ravel(); x3=(q[:,:T,j]-q[:,[0],j]).ravel()
        M=np.c_[x1,x2,x3]
        c,_,_,_=np.linalg.lstsq(M,y,rcond=None)
        out.append(np.r_[c, np.std(y-M@c)])
    return np.array(out)
print('ARX free-space t<=25  [c_v, c_cmd, c_q, resid]')
print('train\n',arx(q_tr,v_tr,A_tr)); print('target\n',arx(q_tg,v_tg,A_tg))
# also with all 100 train episodes
print('train100\n',arx(tr['obs'][:,:,F['joint_pos']],tr['obs'][:,:,F['joint_vel']],tr['actions']))
# handle turning phase: handle angular speed vs time, matched
hq_tr=O_tr[:,:,F['handle_qpos']][:,:,0]; hq_tg=O_tg[:,:,F['handle_qpos']][:,:,0]
hg_tr=O_tr[:,:,F['hinge_qpos']][:,:,0]; hg_tg=O_tg[:,:,F['hinge_qpos']][:,:,0]
def first_cross(x,th): 
    return np.array([np.argmax(r>th) if (r>th).any() else -1 for r in x])
for th in [0.1,0.5,1.0,1.4]:
    a=first_cross(hq_tr,th); b=first_cross(hq_tg,th); print('handle>%.1f first step train/target'%th, a, b)
for th in [0.05,0.1,0.3]:
    a=first_cross(hg_tr,th); b=first_cross(hg_tg,th); print('hinge>%.2f first step train/target'%th, a, b)
```