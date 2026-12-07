HYPOTHESIS: in the target environment robot0's joint-impedance damping is halved (damping ratio 1 → 0.5, kd ≈ 14.5 → 7.3, kp unchanged), so robot0 overshoots and oscillates under the policy's commands, disturbing grasps and the pot; robot1 is unchanged.

No unit is dead: every layer-0 and layer-1 unit varies (std ≈ 0.5), and freezing the least important single unit to its mean changes the actions by 0.006–0.008 on average (the median unit 0.015; mean |a| is 0.58). An explicit damping pathway needs 7 + 7 re-used units, so I must check that freezing them together leaves the learned behaviour essentially intact, overall and per phase. I will also compute the compensation parameters from the identified plant: the (s, K) that best matches robot0's one-step response in the target to the training response. I use the closed-form second-order model, kp = 50, kd 14.14 → 7.07, cross-checked with the data fits of the five clean joints. Position terms are weighted by 1/T so that position and velocity count equally. A combined freeze effect well below the size of the correction (|ΔA| ≈ 2 per rad/s × 0.1 rad/s ≈ 0.2), and similar across phases, would make the repurposing approach acceptable.

```python
def best_sK(ctr, ctg, w=20.0):
    s = (w**2*ctg[0]*ctr[0] + ctg[2]*ctr[2])/(w**2*ctg[0]**2 + ctg[2]**2)
    k = (w**2*ctg[0]*(ctr[1]-ctg[1]) + ctg[2]*(ctr[3]-ctg[3]))/(w**2*ctg[0]**2 + ctg[2]**2)
    res = np.array([w*(ctg[0]*s-ctr[0]), w*(ctg[0]*k+ctg[1]-ctr[1]), ctg[2]*s-ctr[2], ctg[2]*k+ctg[3]-ctr[3]])
    return s, k/0.05, res
s_th, K_th, res_th = best_sK(coeffs(50,14.14), coeffs(50,7.07))
print('theory: s=%.3f K=%.3f per rad/s, residual' % (s_th, K_th), np.round(res_th,4), ' uncompensated residual', np.round(np.array([20*(coeffs(50,7.07)[0]-coeffs(50,14.14)[0]), 20*(coeffs(50,7.07)[1]-coeffs(50,14.14)[1]), coeffs(50,7.07)[2]-coeffs(50,14.14)[2], coeffs(50,7.07)[3]-coeffs(50,14.14)[3]]),4))
for j in [0,1,2,3,5]:
    s_, K_, r_ = best_sK(coeffs(*F[('train',0)][j]), coeffs(*F[('target',0)][j]))
    print(' data j%d: s=%.3f K=%.3f' % (j, s_, K_))
# continuous-time 'torque equivalence' alternative: s=1, K = dkd/(kp*T)
print('torque-equivalent K =', 7.07/(50*0.05))
# combined freeze of 7 least important units in each layer
L0 = [int(k) for k in o0[:7]]; L1 = [int(k) for k in o1[:7]]
print('L0', L0, 'L1', L1)
def freeze_effect(L0, L1, obs):
    x, p0, h0_, p1, h1_, out = policy_forward(W, obs)
    h0c = h0_.copy(); h0c[:, L0] = m0[L0]
    h1c = np.tanh(h0c @ W['W1'].T + W['b1']); h1c[:, L1] = m1[L1]
    return np.clip(h1c @ W['W2'].T + W['b2'],-1,1) - np.clip(h1_ @ W['W2'].T + W['b2'],-1,1)
for name, d in [('train',tr),('target',tg)]:
    D = freeze_effect(L0, L1, d['obs'].reshape(-1,119)).reshape(d['obs'].shape[0],500,16)
    print(name, 'mean|dA| arm0 %.4f grip0 %.4f arm1 %.4f grip1 %.4f' % (np.abs(D[...,0:7]).mean(), np.abs(D[...,7]).mean(), np.abs(D[...,8:15]).mean(), np.abs(D[...,15]).mean()),
          ' by step window:', [round(float(np.abs(D[:,a:b]).mean()),4) for a,b in [(0,20),(20,60),(60,150),(150,500)]],
          ' max|dA| grip0/grip1: %.3f %.3f' % (np.abs(D[...,7]).max(), np.abs(D[...,15]).max()))
```