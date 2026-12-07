HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing that ends only near/at the bar, so with the raised rim the fingertips reach rim level ~12 steps earlier than in training while the gripper is still over the pot wall, hook on it, and the arm wedges.

The dominant surrogate error is a quaternion sign convention (q and −q are the same rotation, but the normalised channels have tiny stds so a flipped sign is a 30-σ error that derails the policy); the finger velocities and accelerations are secondary. I will inspect the sign conventions of the recorded eef_quat / eef_quat_site for both robots (which component is kept positive) and enforce the same convention in the surrogate, then re-run the one-step validation; the one-step action error should fall well below 0.1.

```python
for r in (0,1):
    for key in ['eef_quat','eef_quat_site']:
        Q = O_tr[:,:,F[f'robot{r}_{key}']].reshape(-1,4)
        print(f'robot{r} {key}: comp mean {np.round(Q.mean(0),3)} min {np.round(Q.min(0),3)} max {np.round(Q.max(0),3)}  frac w>0 {np.mean(Q[:,3]>0):.3f} frac x>0 {np.mean(Q[:,0]>0):.3f}')
# compare FK quats at a sample
r=1; t=10; e=0; T=fk_T(O_tr[e,t,F['robot1_joint_pos']],1); Rm=Rot.from_matrix(T[:3,:3])
print('fk eef_quat', np.round((Rm*Rz_eef).as_quat(),3), 'rec', np.round(O_tr[e,t,F['robot1_eef_quat']],3))
print('fk site', np.round((Rm*Rz_site).as_quat(),3), 'rec', np.round(O_tr[e,t,F['robot1_eef_quat_site']],3))
r=0; T=fk_T(O_tr[e,t,F['robot0_joint_pos']],0); Rm=Rot.from_matrix(T[:3,:3])
print('r0 fk eef_quat', np.round((Rm*Rz_eef).as_quat(),3), 'rec', np.round(O_tr[e,t,F['robot0_eef_quat']],3))
print('r0 fk site', np.round((Rm*Rz_site).as_quat(),3), 'rec', np.round(O_tr[e,t,F['robot0_eef_quat_site']],3))
```