HYPOTHESIS: the target gripper's position target ramps ~3x more slowly, delaying finger closure and (via wind-up while the fingers are blocked) delaying release ~2-3x, while the policy's arm timing is configuration-driven, so grasps are missed/toppled and releases overshoot the compartment.

The hover-creep analysis is reassuring: mapped through a fitted local Jacobian (R²≈0.98–0.99), the residual creep of the held roll joints after placing is small (median 0.15–0.35 cm/s), directed mostly upward and away from the carton (toward-carton >0.3 cm/s in 14% of episodes, downward in 1%), while the hand hovers ~15 cm above the carton — so the saved uniform dilation does not need joint-specific exceptions. As a last robustness check of the gripper logic under the new regime, I evaluate the edited policy on the recorded target carry phases (where perceived velocities are 2.4× inflated, a harsher-than-expected condition): the close command must stay closed while carrying, and the open decision must still occur over the compartment in the recorded release windows; I also tabulate the predicted gripper decisions of the edited vs original policy on all target observations by phase.

```python
A_edit_tg = policy_act(Wcur, tg['obs'].reshape(-1,64)).reshape(20,500,8)
A_orig_tg = policy_act(W, tg['obs'].reshape(-1,64)).reshape(20,500,8)
print('sanity: original forward reproduces recorded target actions: max diff', np.abs(A_orig_tg - tg['actions']).max().round(4))
ph = tg['phases']
lift_m = ph[:,:,2]; carry_m = ph[:,:,3]
print('target lift/carry steps: n=%d; orig gripper>0: %.3f ; edited gripper>0: %.3f' % (lift_m.sum(), (A_orig_tg[:,:,7][lift_m]>0).mean(), (A_edit_tg[:,:,7][lift_m]>0).mean()))
# release windows in target: from open command to place in recorded successes
for e, op, nn, tmv, gq, drift in r_tg:
    e=int(e); op=int(op); pl=int(op+nn)
    print(f'seed {seeds[e]:2d}: open cmd at {op}; orig gripper cmd {A_orig_tg[e,op-3:op+3,7].round(1)} ; edited {A_edit_tg[e,op-3:op+3,7].round(1)} ; edited arm |a| mean {np.abs(A_edit_tg[e,op-3:op+3,:7]).mean():.2f} vs orig {np.abs(A_orig_tg[e,op-3:op+3,:7]).mean():.2f}')
# overall by-phase agreement of gripper sign on target obs
lab_tg = np.where(ph[:,:,4],'after_place',np.where(lift_m,'lift/carry',np.where(ph[:,:,1],'grasped_low','approach')))
for p in ['approach','grasped_low','lift/carry','after_place']:
    m = lab_tg==p
    agree = (np.sign(A_edit_tg[:,:,7][m])==np.sign(A_orig_tg[:,:,7][m])).mean()
    print(f'{p:12s} n={m.sum():6d} gripper sign agreement {agree:.3f}')
```