HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy closes the gripper on its plunge trigger with almost no regard to the hand's height above the carton, so on the shorter carton the fingers close around its top edge; a height comparator on rel z that vetoes the close until the grip site is within 4 cm above the carton centre makes the grasp depth follow the carton.

h1 unit 137 can be replaced by its mean with ≤ 0.043 action change on every recorded observation (none > 0.05), so it is the veto unit. No h0 unit is constant, so I will choose the h0 unit whose replacement by its mean changes the clipped actions least over all recorded observations (scanning all 256), and also check its cost on the critical plunge/hold samples. I also verify that rel z (gripper-frame, lagged) equals eef z − milk z of the previous step during the approach/plunge (gripper pointing down), which is what the comparator assumes.

```python
# scan h0 units for removal cost (clipped actions, all recorded obs)
W1 = W['W1']
pre1_all = pre1  # (N,256)
costs = np.zeros(256); costs_mean = np.zeros(256); costs_grip = np.zeros(256)
for u in range(256):
    m = h0[:,u].mean()
    pre1_mod = pre1_all + np.outer(m - h0[:,u], W1[:,u])
    h1_mod = np.tanh(pre1_mod); out_mod = np.clip(h1_mod @ W['W2'].T + W['b2'], -1, 1)
    d = np.abs(out_mod - a_base); costs[u] = d.max(); costs_mean[u] = d.mean(); costs_grip[u] = d[:,7].max()
best = np.argsort(costs)[:8]
print('h0 units with smallest max action change:', best, costs[best].round(3), 'mean', costs_mean[best].round(4), 'grip max', costs_grip[best].round(3))
best_m = np.argsort(costs_mean)[:8]
print('h0 units with smallest mean action change:', best_m, costs_mean[best_m].round(4), 'max', costs[best_m].round(3))
# rel z vs eef z - milk z (lagged)
seg = TR['obs'][1]
print('rel z vs (eefz-milkz) prev step, approach/plunge steps 20..110: max abs diff %.4f' % np.abs(seg[21:111,2] - (seg[20:110,51]-seg[20:110,9])).max())
allrel = TR['obs'][:, 1:200, 2]; allgeo = TR['obs'][:, 0:199, 51] - TR['obs'][:, 0:199, 9]
print('over all train eps steps 1..199: pct 50/90/99 of |rel z - (eefz-milkz)_{t-1}|:', np.percentile(np.abs(allrel-allgeo),[50,90,99]).round(4))
```