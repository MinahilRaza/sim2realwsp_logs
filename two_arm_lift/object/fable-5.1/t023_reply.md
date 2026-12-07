HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing that ends only near/at the bar, so with the raised rim the fingertips reach rim level ~12 steps earlier than in training while the gripper is still over the pot wall, hook on it, and the arm wedges.

The impedance model reproduces the recorded joint motion almost exactly (one-step error ≤0.0006 rad vs 0.004-0.008 rad per-step motion), so a kinematic closed-loop surrogate of the approach is feasible. To reconstruct the full 119-dim observation I still need three conventions from the data: how joint_acc is computed (I expect Δvelocity/dt), the fixed rotation between my FK flange frame and the recorded eef_quat / eef_quat_site, and how the finger joints respond to the gripper action (a first-order model toward open/closed targets). I will check each against the recorded data; small residuals mean the surrogate can be trusted for the approach phase (before contact), which I will then verify by re-simulating training episodes and comparing to the recorded arcs.

```python
# 1) joint acc convention
e=0
dv = (O_tr[e,1:,F['robot0_joint_vel']]-O_tr[e,:-1,F['robot0_joint_vel']])/dt
acc = O_tr[e,1:,F['robot0_joint_acc']]
print('acc vs dv/dt corr per joint', [np.round(np.corrcoef(dv[:,j],acc[:,j])[0,1],3) for j in range(7)])
print('acc sample', np.round(acc[5],3), 'dv/dt', np.round(dv[5],3), 'ratio', np.round(acc[5]/dv[5],2))
acc_prev = O_tr[e,:-1,F['robot0_joint_acc']]
print('acc_t+1 vs dv_t corr', [np.round(np.corrcoef(dv[:,j],acc_prev[:,j])[0,1],3) for j in range(7)])
# 2) eef quaternion conventions: compute FK rotation and compare with recorded quats
from scipy.spatial.transform import Rotation as Rot
def fk_T(q, robot):
    pos,yaw=BASE[robot]; return base_T(pos,yaw)@fk_flange(q)
for r in (0,1):
    qs=F[f'robot{r}_joint_pos']
    for key in ['eef_quat','eef_quat_site']:
        Rs=[]
        for e2 in range(0,100,10):
            for t in [0,50,200]:
                T=fk_T(O_tr[e2,t,qs],r); Rfk=Rot.from_matrix(T[:3,:3]); Rrec=Rot.from_quat(O_tr[e2,t,F[f'robot{r}_{key}']])
                Rs.append((Rfk.inv()*Rrec))   # offset such that Rrec = Rfk * Roff
        rv = np.array([x.as_rotvec() for x in Rs]); print(f'robot{r} {key}: offset rotvec mean {np.round(rv.mean(0),3)} spread {np.round(rv.std(0),4)}')
# 3) gripper finger model: qpos response to action
g=O_tr[:, :, F['robot0_gripper_qpos']]; gv=O_tr[:, :, F['robot0_gripper_qvel']]; ga=A_tr[:,:,7]
print('finger qpos range', g.min(), g.max(), ' finger1 vs -finger2 corr', np.corrcoef(g[:,:,0].ravel(), -g[:,:,1].ravel())[0,1])
# relation of delta qpos to action, free fingers (t<30)
dq_f = g[:,1:30,0]-g[:,:29,0]; a_f = ga[:,:29]; q_f = g[:,:29,0]
for lo,hi in [(-1,-0.5),(-0.5,0),(0,0.5),(0.5,1.01)]:
    m=(a_f>=lo)&(a_f<hi); print(f'a in [{lo},{hi}): mean dq {dq_f[m].mean():+.4f}, mean q {q_f[m].mean():.3f}, n {m.sum()}')
```