HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm (2-step dead time + half stiffness) responds with only ≈0.62× the velocity for the same commands, so the cue fires too early and the coordination breaks.

The surrogate's very first action differs from the recorded one (a1 = −1, a7 = +1 instead of +1, −1) even though it starts from the recorded initial state, so my observation model must differ from the recorded obs[0] in some field — a bug to fix before the surrogate can be trusted. I will compare the surrogate's first observation with the recorded one field by field.

```python
e=2; o0=tr['obs'][e,0]
S_dbg = Surrogate2(AB_tr,0,W)
q=o0[14:21]; osur,eef = S_dbg.obs(q, np.zeros(7), np.zeros(7), 0.020833, 0.0, o0[7:10], o0[10:14], o0[7:10], o0[10:14], True)
d = osur-o0
for i in np.where(np.abs(d)>1e-4)[0]:
    print(i, field_of(i), 'rec %.5f sur %.5f'%(o0[i], osur[i]))
print('policy on rec', np.round(policy_act(W,o0[None])[0],2)); print('policy on sur', np.round(policy_act(W,osur[None])[0],2))
```