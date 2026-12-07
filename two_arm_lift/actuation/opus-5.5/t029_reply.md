HYPOTHESIS: robot0's joint damping is halved in the target environment. When its commands saturate during the approach, robot0 reaches its handle at up to twice the training joint speed (0.19–0.25 vs 0.09–0.15 rad/s) and bumps the pot. These pushes start the failure chain (robot1 misses its handle, or the pot is rotated).

The event analysis shows the mechanism. In target episodes the pot is pushed or rotated before both grasps hold in 18 of 20 episodes, versus brief, weak events in 11 of 20 training episodes. In the failures the pushes are long (seed 7: 67 steps, seed 8: 95, seeds 9 and 10: 52–54) and robot0 is moving at 0.19–0.25 rad/s within 3–5 cm of its handle, with 35–50% of its joints commanded at saturation. Any linear compensation (s, K) leaves the target's steady speed at 0.177·min(pre, 2) rad/s instead of the training 0.177·min(pre, 1). That is because the target plant's top speed at |a| = 1 is twice the training one, and the policy's pre-clip drive is often 1.3–2. To decide whether this justifies adding a speed limiter, I need the training speed envelope: the per-joint maximum and high percentiles of robot0's |v| in training, the share of target joint-steps above it, and how A's predicted steady speed at the recorded pre values compares with the training cap. A sharp training cap near 0.18 rad/s, exceeded in an important share of target approach steps, would support a limiter tied to that physical constant (kp·0.05/kd_train).

```python
v_tr = np.abs(tr['obs'][:,:,40:47]); v_tg = np.abs(tg['obs'][:,:,40:47])
print('train robot0 |v| per joint: p99 ', np.round(np.percentile(v_tr.reshape(-1,7),99,axis=0),3), ' p99.9', np.round(np.percentile(v_tr.reshape(-1,7),99.9,axis=0),3), ' max', np.round(v_tr.reshape(-1,7).max(0),3))
print('target robot0 |v| per joint: p99', np.round(np.percentile(v_tg.reshape(-1,7),99,axis=0),3), ' max', np.round(v_tg.reshape(-1,7).max(0),3))
print('share of target joint-steps above training per-joint max:', np.round((v_tg > v_tr.reshape(-1,7).max(0)).mean(0),4), ' above 0.18:', round(float((v_tg>0.18).mean()),4))
v1_tr = np.abs(tr['obs'][:,:,90:97]); v1_tg = np.abs(tg['obs'][:,:,90:97])
print('robot1 max train', np.round(v1_tr.reshape(-1,7).max(0),3), ' target', np.round(v1_tg.reshape(-1,7).max(0),3))
# steady-state speed predicted for recorded pre in approach states (t<80, no grasp0) under train plant, target-unfixed, A-law
o = tg['obs'][:, :80].reshape(-1,119); m = ~tg['phases'][:, :80, 2].reshape(-1)
pre = preclip(W, o[m])[:, 0:7]
vss_tr = 0.177*np.clip(pre,-1,1); vss_tg = 0.354*np.clip(pre,-1,1)
# A law steady state: v = 0.354*clip(s pre - K v): solve piecewise
s_, K_ = 0.87, 2.0
vA = 0.354*s_*pre/(1+0.354*K_); zA = s_*pre - K_*vA; vA = np.where(np.abs(zA)>1, 0.354*np.sign(pre), vA)
print('approach states: median |v_ss| train-plant %.3f, target unfixed %.3f, A-law %.3f; share |v_ss|>0.18: train %.3f unfixed %.3f A %.3f' % (np.median(np.abs(vss_tr)), np.median(np.abs(vss_tg)), np.median(np.abs(vA)), (np.abs(vss_tr)>0.18).mean(), (np.abs(vss_tg)>0.18).mean(), (np.abs(vA)>0.18).mean()))
```