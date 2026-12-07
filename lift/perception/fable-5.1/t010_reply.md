HYPOTHESIS: the target environment corrupts only the cube-position sensor (+1.00 cm x-bias, 3 mm white noise on cube_pos / gripper_to_cube_pos); the bias shifts the policy's grasp 1 cm off its learned set point, producing edge/diagonal grasps that the oscillating arm shakes loose.

The counterfactual confirms the bias acts through the network in a systematic way: adding +1 cm to cube_x/g2c_x on clean training observations shifts the mean commands of joints 3 and 6 by +0.08 and the gripper command by −0.05 to −0.09 in every phase (small per step, but persistent, so the closed loop settles 1 cm away), whereas the 3 mm noise produces zero-mean jitter mostly on joint 2 (rms 0.2–0.27, on top of a command that already alternates ±1). The normalised inputs stay below 5 in magnitude, so the clip at ±10 is inactive and a first-layer bias shift exactly implements "subtract 1 cm from the observed cube x". I will now compute b0 ← b0 − 0.01·(W0[:,0]/σ0 + W0[:,7]/σ7), verify it reproduces the original policy on de-biased observations to machine precision, check that its actions on the target rollouts move toward the training actions in the matched early steps (before trajectories diverge), and save it as the first candidate; I will also re-estimate the bias with more digits over all at-rest steps.

```python
# precise bias estimate over at-rest steps 10..70 (cube resting, same true pose in both envs)
dd = obs_tg[:,10:70,0:3] - obs_tr[:20,10:70,0:3]
print('bias estimate xyz:', dd.mean(axis=(0,1)).round(5), ' sem:', (dd.std(axis=(0,1))/np.sqrt(dd.shape[0]*dd.shape[1])).round(5), ' noise std per axis:', dd.std(axis=(0,1)).round(5))
BIAS_X = 0.01
W0, b0 = load_original('W0'), load_original('b0')
b0_new = b0 - BIAS_X*(W0[:,0]/std[0] + W0[:,7]/std[7])
W_fix = dict(W); W_fix['b0'] = b0_new
shift = np.zeros(60); shift[0]=BIAS_X; shift[7]=BIAS_X
a_edit = policy_act(W_fix, obs_tg.reshape(-1,60)); a_ref = policy_act(W, (obs_tg-shift).reshape(-1,60))
print('max |edited(target obs) - original(target obs - 1cm)|:', np.abs(a_edit-a_ref).max())
# sanity: recorded target actions reproduced by original forward pass?
print('max |recorded target actions - original forward|:', np.abs(act_tg.reshape(-1,8) - policy_act(W, obs_tg.reshape(-1,60))).max())
# early steps (0-3): compare actions on target obs (edited vs original) with the training actions at the same state
for t in range(3):
    ao = policy_act(W, obs_tg[:,t]); ae = policy_act(W_fix, obs_tg[:,t]); at = act_tr[:20,t]
    print(f't={t}: mean|orig-train|={np.abs(ao-at).mean(axis=0).round(3)}  mean|edit-train|={np.abs(ae-at).mean(axis=0).round(3)}')
# hold-phase set point check: original policy on train obs vs edited policy on target obs: distribution of a7 and arm cmds
print('hold a7 mean: train/orig', act_tr[:20,150:450,7].mean().round(3), ' target/orig', act_tg[:,150:450,7].mean().round(3), ' target/edited', a_edit.reshape(20,500,8)[:,150:450,7].mean().round(3))
```