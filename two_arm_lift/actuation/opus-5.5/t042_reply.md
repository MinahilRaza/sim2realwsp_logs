HYPOTHESIS: Robot0's joint-impedance damping is roughly halved in the target environment, so robot0 overshoots and moves too fast, disturbing the pot before and during the grasp.

On average, edit A follows its intended form clip(s*pre - K*v) closely. The residual is about 0.03-0.06 per joint with no systematic bias (|mean| at most 0.016). So the large j6 shift seen in run 40 was local to that window, not a systematic error. The residual is, however, about half the size of the intended correction (|K*v| is about 0.06-0.14 in the target). It also leaks into robot1 and the grippers (0.03-0.06), which should be untouched. This leak is the cost of taking the 14 repurposed units away from their original jobs.

Next I will check whether other units would be cheaper to repurpose. I will rank every layer-0 and layer-1 unit by how much the outputs would change if its activation were frozen at its mean. If several units cost clearly less than the ones A uses, rebuilding A with them reduces the side effects without changing its logic. If A's units are already among the cheapest, the residual is the floor of this approach and I keep it.

```python
obs_all = np.concatenate([tr['obs'].reshape(-1,119), tg['obs'].reshape(-1,119)])
rng = np.random.default_rng(0)
idx = rng.choice(len(obs_all), 20000, replace=False)
O = obs_all[idx]
x, pre0, h0, pre1, h1, out = [np.asarray(t) for t in policy_forward(Wo, O)]
W0o,b0o,W1o,b1o,W2o,b2o = [Wo[n] for n in ['W0','b0','W1','b1','W2','b2']]
outc = np.clip(out, -1, 1)
# L1 freeze cost: replace h1_u with its mean
cost1 = np.zeros(256)
for u in range(256):
    d = np.outer(h1[:, u]-h1[:, u].mean(), W2o[:, u])
    cost1[u] = np.abs(np.clip(out - d, -1, 1) - outc).mean()
# L0 freeze cost: replace h0_u with its mean, propagate
cost0 = np.zeros(256)
for u in range(256):
    dp1 = np.outer(h0[:, u]-h0[:, u].mean(), W1o[:, u])
    h1n = np.tanh(pre1 - dp1)
    o2 = h1n @ W2o.T + b2o
    cost0[u] = np.abs(np.clip(o2, -1, 1) - outc).mean()
L0A = [7, 20, 230, 221, 17, 223, 101]; L1A = [150, 107, 155, 76, 71, 166, 203]
print('L0 used costs', np.round(cost0[L0A], 4), 'rank', [int((cost0 < cost0[u]).sum()) for u in L0A])
print('L1 used costs', np.round(cost1[L1A], 4), 'rank', [int((cost1 < cost1[u]).sum()) for u in L1A])
print('L0 cheapest 15', np.argsort(cost0)[:15], np.round(np.sort(cost0)[:15], 4))
print('L1 cheapest 15', np.argsort(cost1)[:15], np.round(np.sort(cost1)[:15], 4))
print('h0 std of cheapest L0', np.round(h0[:, np.argsort(cost0)[:10]].std(0), 3))
print('h1 std of cheapest L1', np.round(h1[:, np.argsort(cost1)[:10]].std(0), 3))
```