HYPOTHESIS: in the target environment robot0's joint-impedance damping is halved (kd ≈ 14.5–15.5 → ≈ 7.2–8.5 on j0–j3 and j5, a ratio of 0.50 ± 0.01; damping ratio 1 → 0.5; kp unchanged ≈ 50; robot1 identical). Robot0 overshoots and oscillates under the policy's commands, disturbing grasps and the pot.

The clean early-step fits leave little doubt: robot0's kd ratio target/train is 0.505, 0.505, 0.547, 0.496, 0.491 on j0, j1, j2, j3, j5 (j4 and j6 are noisier, with smaller motions and wrist-limit effects). Robot1's kd changes by < 0.2. The compensation that makes a target-environment step reproduce the training response is the same for every reliable joint and matches closed-form theory for kd 14.14 → 7.07: rescale robot0's arm command by s ≈ 0.85–0.90, and add velocity feedback ≈ −1.9…−2.2 action units per rad/s. So the physically correct fix is to make the policy supply the damping the controller lost: a0..a6 ← s·a − k·v_robot0. Implementing the per-joint velocity term needs a near-linear pathway from robot0_joint_vel inputs to robot0's outputs, which in this architecture means re-using 7 layer-0 and 7 layer-1 units. So first I will find the least important units. For each unit I measure the effect of freezing it to its mean (mean absorbed into the next layer's bias) on all 16 outputs, over training and target observations. Units whose freezing changes the actions by < 0.01 would make the edit essentially lossless for the learned behaviour.

```python
Ob_tr = tr['obs'].reshape(-1,119); Ob_tg = tg['obs'].reshape(-1,119)
rng = np.random.default_rng(1)
S = np.concatenate([Ob_tr[rng.choice(len(Ob_tr), 15000, replace=False)], Ob_tg[rng.choice(len(Ob_tg), 5000, replace=False)]])
x, p0, h0, p1, h1, out = policy_forward(W, S)
base = np.clip(h1 @ W['W2'].T + W['W2'][:,0]*0 + W['b2'], -1, 1)
m0 = h0.mean(0); s0 = h0.std(0); m1 = h1.mean(0); s1 = h1.std(0)
# layer-1 unit freeze effect (exact: output linear in h1)
eff1 = np.array([np.abs(np.clip(base + 0,-1,1) - np.clip((h1 @ W['W2'].T + W['b2']) + np.outer(m1[k]-h1[:,k], W['W2'][:,k]), -1, 1)).mean() for k in range(256)])
# layer-0 freeze effect via forward through layer1
eff0 = np.zeros(256)
for k in range(256):
    h0c = h0.copy(); h0c[:,k] = m0[k]
    h1c = np.tanh(h0c @ W['W1'].T + W['b1'])
    eff0[k] = np.abs(np.clip(h1c @ W['W2'].T + W['b2'],-1,1) - base).mean()
o0 = np.argsort(eff0); o1 = np.argsort(eff1)
print('layer0 least important:', [(int(k), round(float(eff0[k]),5), round(float(s0[k]),4), round(float(m0[k]),3)) for k in o0[:15]])
print('layer1 least important:', [(int(k), round(float(eff1[k]),5), round(float(s1[k]),4), round(float(m1[k]),3)) for k in o1[:15]])
print('layer0 eff percentiles', np.round(np.percentile(eff0,[0,10,50,90]),4), ' layer1', np.round(np.percentile(eff1,[0,10,50,90]),4))
print('base mean |a|', np.abs(base).mean())
```