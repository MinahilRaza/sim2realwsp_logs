HYPOTHESIS: the target gripper's position target ramps ~3x more slowly (0.0207 vs ~0.06 m/s), which both delays finger closure and — because the ramped target winds up to fully-closed while the fingers are blocked by the carton — delays release by ~20 steps instead of ~7, so the configuration-timed policy carries off before the grasp holds and drifts ~20+ cm past the drop point before the carton falls.

The release analysis explains seed 17: in training the carton lands a median 9 steps after the open command (≈7 steps of target wind-up + the fall) while the hand drifts 9 cm; with a 3x slower ramp the wind-up alone takes ~20 steps (gq stayed at 0.0198 for 12 steps after the open command in seed 17) and the hand drifts far outside the compartment. A finger-velocity gate cannot see the wind-up (fingers do not move), while a uniform arm time-dilation handles both the closing and the release consistently; its weak points are output saturation and the velocity inputs. I now check how the policy's velocity/acceleration inputs behave (joint_acc looked almost constant) and separate the policy's sensitivity to joint_vel from joint_acc, to decide how to compensate the inputs under a slowdown.

```python
ja_tg = tg['obs'][:,:,42:49]; ja_tr = tr['obs'][:,:,42:49]
print('joint_acc mean train', ja_tr.mean(axis=(0,1)).round(3), ' target', ja_tg.mean(axis=(0,1)).round(3))
print('joint_acc std   train', ja_tr.std(axis=(0,1)).round(3), ' target', ja_tg.std(axis=(0,1)).round(3))
print('normalisation mean acc', NORM['obs_mean'][42:49].round(3), ' std', np.sqrt(NORM['obs_var'][42:49]).round(3))
print('normalisation mean vel', NORM['obs_mean'][35:42].round(3), ' std', np.sqrt(NORM['obs_var'][35:42]).round(3))
print('normalisation mean gqvel', NORM['obs_mean'][62:64].round(4), ' std', np.sqrt(NORM['obs_var'][62:64]).round(4))
print('clip_obs', NORM['clip_obs'], 'eps', NORM['epsilon'])
# relation of acc to vel/action: is acc ~ k*(a*0.05*kp ...)? check corr of acc with (action) and with vel
a_prev = tr['actions'][:,:-1,:7]
for j in range(7):
    c1 = np.corrcoef(ja_tr[:,1:,j].ravel(), a_prev[:,:,j].ravel())[0,1]
    c2 = np.corrcoef(ja_tr[:,1:,j].ravel(), jv[:,1:,j].ravel())[0,1]
    c3 = np.corrcoef(ja_tr[:,1:,j].ravel(), (jv[:,1:,j]-jv[:,:-1,j]).ravel())[0,1]
    print(f'joint {j}: corr(acc, prev action)={c1:.2f}  corr(acc, vel)={c2:.2f} corr(acc, dvel)={c3:.2f}')
# sensitivity separately
obs_f = tr['obs'].reshape(-1,64)
a0 = policy_act(W, obs_f)
for name, sl in [('joint_vel', slice(35,42)), ('joint_acc', slice(42,49)), ('gripper_qvel', slice(62,64))]:
    o = obs_f.copy(); o[:, sl] *= 1/3
    print(name, 'x1/3 -> mean |da|', np.abs(policy_act(W,o)-a0).mean(axis=0).round(3))
```