HYPOTHESIS: The target environment corrupts the carton's position observation, not the physics. milk_pos, and consistently milk_to_eef_pos, appear to carry a roughly constant bias of about (+1.4, +1.5, 0) cm in world frame plus about 3 mm of per-step noise. The policy therefore reaches and grasps about 2 cm off the true carton.

At step 0, target milk_pos is offset from the training value (same seed, same true initial state) by about (+0.014, +0.015, ~0) m in every episode. milk_to_eef_pos, which should be exactly 0 at step 0, instead equals that offset rotated into the gripper frame, so both carton-position fields seem to share the same world-frame perturbation. The carton is static at rest, yet target milk_pos fluctuates (std about 3 mm) while training milk_pos does not. Next I'll use the period before the arm touches the carton, when the true carton sits at its training start pose, to characterise the perturbation precisely: mean bias, noise std, temporal correlation, and whether it is the same in every episode. I'll also test the alternative that the carton really sits elsewhere. The ground-truth reach flag (true distance < 5 cm) should agree with the distance computed from the de-biased position, not the observed one.

```python
# residual at rest: target obs milk_pos minus true initial position (train step 0), steps before any contact
res_all=[]; 
for e in range(20):
    T = 40
    r = o_tg[e,:T,F['milk_pos']] - o_tr[e,0,F['milk_pos']]
    res_all.append(r)
    if e<6: print(tg['seed'][e], 'mean', r.mean(0).round(4), 'std', r.std(0).round(4))
res_all=np.array(res_all)
print('overall mean', res_all.reshape(-1,3).mean(0), 'std', res_all.reshape(-1,3).std(0))
print('per-episode mean spread', res_all.mean(1).std(0))
# autocorrelation of noise
n = res_all - res_all.mean(1,keepdims=True)
for lag in [1,2,5]:
    print('lag',lag,'autocorr', [np.corrcoef(n[:,:-lag,k].ravel(), n[:,lag:,k].ravel())[0,1].round(3) for k in range(3)])
# milk_to_eef_pos residual vs true relative position (lagged)
def relp(milk, o):
    R = Rot.from_quat(o[:, F['eef_quat']])
    return R.inv().apply(milk - o[:, F['eef_pos']])
rr=[]
for e in range(20):
    true_rel = relp(np.repeat(o_tr[e,0:1,F['milk_pos']],40,0), o_tg[e,:40])
    # obs at t+1 = rel at t
    d = o_tg[e,1:40,0:3] - true_rel[:-1]
    # rotate back to world
    R = Rot.from_quat(o_tg[e,:39,F['eef_quat']])
    rr.append(R.apply(d))
rr=np.array(rr)
print('milk_to_eef residual (world frame) mean', rr.reshape(-1,3).mean(0), 'std', rr.reshape(-1,3).std(0))
# is the milk_to_eef noise the same as the milk_pos noise at the same step?
print('corr milk_pos noise(t) vs m2e noise(t+1):', [np.corrcoef(res_all[:,:39,k].ravel(), rr[:,:,k].ravel())[0,1].round(3) for k in range(3)])
print('corr milk_pos noise(t+1) vs m2e noise(t+1):', [np.corrcoef(res_all[:,1:40,k].ravel(), rr[:,:,k].ravel())[0,1].round(3) for k in range(3)])
```