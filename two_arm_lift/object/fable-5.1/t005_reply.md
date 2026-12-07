HYPOTHESIS: the target pot is ~20% larger (handles 2.8 cm higher, 1.4 cm further out); the policy, which was trained with handles always at z=0.93 before lift, reads the raised handle/pot height as a different task state and parks its grippers ~2.5 cm above and ~4 cm inside the handles, so robot0 (and often robot1) never grasps.

In the target rollouts the grippers settle at a steady offset from their handles (robot0: ~4 cm toward the pot centre in y and ~2.5 cm above the handle) instead of converging to ~0 as in training; the pot never moves. I need to know whether the arm is pushing against an obstacle (large commanded joint deltas, non-zero velocities) or whether the policy itself has stopped commanding motion (actions near zero, i.e. it believes it is in position). I will inspect the arm actions, joint velocities and gripper state in the stuck phase, and then run a counterfactual forward pass on the target observations with the pot-geometry offsets removed (pot z −1.4 cm, handle z −2.8 cm, handle y pulled 1.4 cm toward centre) to see how strongly those input channels drive the action difference. If the actions in the stuck phase are near zero and the counterfactual restores training-like actions, the fault is in how the network reads the object inputs.

```python
W = {n: load(n) for n in NAMES}
print({n: W[n].shape for n in NAMES}); print('edited', edited())
print('norm keys', list(NORM.keys()) if hasattr(NORM,'keys') else type(NORM))
k=0; s=seeds_tg[k]
# verify forward pass reproduces recorded actions
pa = policy_act(W, O_tg[k,:50]); print('max |policy_act - recorded| target', np.abs(pa - A_tg[k,:50]).max())
pa = policy_act(W, O_tr[s,:50]); print('max |policy_act - recorded| train', np.abs(pa - A_tr[s,:50]).max())
print('stuck phase target seed0, t=100..300 every 50: arm0 actions, joint vel norms')
for t in [100,150,200,250,300,400]:
    print(t, 'a0', np.round(A_tg[k,t,:7],2), 'a1', np.round(A_tg[k,t,8:15],2), '|qd0|', np.round(np.linalg.norm(O_tg[k,t,40:47]),3), '|qd1|', np.round(np.linalg.norm(O_tg[k,t,89:96]),3), 'grip qpos0', np.round(O_tg[k,t,65:67],3), 'grip qpos1', np.round(O_tg[k,t,114:116],3))
print('train seed0 hold phase t=200,300: a0', np.round(A_tr[s,200,:7],2), np.round(A_tr[s,300,:7],2), 'grip qpos0', np.round(O_tr[s,300,65:67],3))
# mean |arm action| over t in [100,400] train vs target
print('mean |arm act| train', np.abs(A_tr[:,100:400,:7]).mean(), np.abs(A_tr[:,100:400,8:15]).mean(), 'target fail', np.abs(A_tg[~tg['success'],100:400,:7]).mean(), np.abs(A_tg[~tg['success'],100:400,8:15]).mean())
```