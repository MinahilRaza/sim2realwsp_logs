HYPOTHESIS: the target environment corrupts only the cube-position sensor (+1.0 cm x-bias, 3 mm white noise on cube_pos / gripper_to_cube_pos); the policy, which already drives the gripper command with jittery near-saturated outputs, is pushed by the bias/noise into opening the gripper during the hold, so the cube is dropped.

The three dropped cubes all show the same signature: the fingers were closed on the cube (finger qpos ≈ 0.006–0.02) and then within ~5 steps close further to ≈ 0.002 — the cube left the fingers — with the gripper command having dipped well below +1 (to −1, 0.1 and −0.5) shortly before. Interestingly the policy's actions are strongly oscillatory even in training (step-to-step std 0.7–1.5 for all actions, a7 mean only 0.54 during holding), so the hold is already marginal and the sensor error tips it over. I will now look at the steps right before each drop (a7, finger qpos, observed gripper-to-cube vector, cube z) and compare a7 statistics during the hold between training and target, to see whether the "open" commands correlate with the noisy/biased cube-position reading (e.g. large observed |g2c|) — which would mean the gripper-open pathway is driven by the cube-position inputs.

```python
for e in [0, 10, 11]:
    z = obs_tg[e,:,2]; idx = np.where(z>0.84)[0]; t_drop = idx[-1]
    print(f'--- target ep {e}, drop around step {t_drop}')
    for t in range(t_drop-14, t_drop+3):
        print(t, 'a7=%6.3f'%act_tg[e,t,7], 'finger=%.4f'%obs_tg[e,t,56], 'cubez=%.4f'%obs_tg[e,t,2], 'g2c=', obs_tg[e,t,7:10].round(4), '|g2c|=%.4f'%np.linalg.norm(obs_tg[e,t,7:10]), 'a0:7 =', act_tg[e,t,:7].round(2))
# relation between a7 and observed |g2c| during hold, train vs target
def hold_stats(O, A, eps):
    g = np.linalg.norm(O[eps,150:450,7:10],axis=-1).ravel(); a7 = A[eps,150:450,7].ravel()
    for lo,hi in [(0,0.01),(0.01,0.02),(0.02,0.03),(0.03,0.05),(0.05,1)]:
        m=(g>=lo)&(g<hi); 
        if m.sum(): print(f'  |g2c| in [{lo},{hi}): n={m.sum()}, mean a7={a7[m].mean():.3f}, frac a7<0={np.mean(a7[m]<0):.3f}')
print('train:'); hold_stats(obs_tr, act_tr, list(range(20)))
print('target:'); hold_stats(obs_tg, act_tg, list(range(20)))
```