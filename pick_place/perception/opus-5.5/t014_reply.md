HYPOTHESIS: The target corrupts the carton-position sensor with a constant world-frame bias b ≈ (+0.015, +0.015, 0) m plus white noise (≈ 3 mm). The policy is hurt mainly through milk_to_eef_pos, which carries the orientation-dependent error R^T·b. That error distorts the pre-grasp arm actions by about 0.09 and the gripper command by about 0.06 on average; milk_pos causes only 0.012.

Applying the measured corruption to the 100 training rollouts and comparing actions with the clean ones shows three things. The policy is about 7× more sensitive to the bias through the m2e pathway than through milk_pos. The white noise adds only about 0.017 mean action change, a fifth of the bias effect. The bias effect is largest before the grasp, exactly where target episodes fail. So the fix must cancel R^T·b in the m2e inputs, which depends on gripper orientation and is therefore not a constant. Next I will look at the eef_quat convention and spread (sign flips, typical gripper-down form). I will then compare three ways to express R(q)^T·b linearly in the inputs: a constant at a reference orientation, a first-order Taylor expansion in eef_quat around a reference orientation, and a linear expression in the wrist-joint cos/sin features. Each is scored by its error in metres over the training states.

```python
Q = Otr[:,:,52:56].reshape(-1,4)
print('eef_quat percentiles x,y,z,w:\n', np.percentile(Q,[1,10,50,90,99],axis=0).round(3))
print('w>0 frac', (Q[:,3]>0).mean(), 'x>0 frac', (Q[:,0]>0).mean())
# sign flips within episodes
qq = Otr[:,:,52:56]
flips = (np.sum(qq[:,1:]*qq[:,:-1],axis=-1)<0).sum()
print('sign flips (consecutive dot<0):', flips)
print('quat_site vs quat diff', np.abs(Otr[:,:,56:60]-Otr[:,:,52:56]).max())
Rinv = Rot.from_quat(Q).inv()
E_true = Rinv.apply(np.broadcast_to(b_est,(len(Q),3)))
pre_f = pre.reshape(-1); hold_f = hold.reshape(-1)
print('m2e bias (gripper frame) pre-grasp mean', E_true[pre_f].mean(0).round(4), 'std', E_true[pre_f].std(0).round(4))
print('m2e bias hold mean', E_true[hold_f].mean(0).round(4), 'std', E_true[hold_f].std(0).round(4))
print('m2e bias all mean', E_true.mean(0).round(4), 'std', E_true.std(0).round(4))
# joint angles at pre-grasp
J = Otr[:,:,14:21].reshape(-1,7)
print('joint pos pre-grasp mean', J[pre_f].mean(0).round(3), 'std', J[pre_f].std(0).round(3))
print('joint pos hold mean', J[hold_f].mean(0).round(3), 'std', J[hold_f].std(0).round(3))
```