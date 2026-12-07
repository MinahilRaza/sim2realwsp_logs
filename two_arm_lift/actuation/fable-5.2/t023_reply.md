HYPOTHESIS: Robot0's joint controller has about half its damping in the target environment; the policy keeps the two arms in step by issuing commands at or beyond the clip limit and relying on the damping-limited speed, and robot0's descent command (joint 1) is held high by robot1's progress, so a faster robot0 arrives early while its command is still saturated and hits the handle at up to twice the training speed.

The group swap shows something I had not expected: the strongest single influence on robot0's joint-1 command is robot1's state. Putting robot1's late state into an early state lowers the command by 1.0, and the reverse raises it by 1.5, more than robot0's own joint positions (0.2 and 0.8), its velocities (0.4 and 0.6) or its distance to the handle (0.2 and 0.4). So the policy times robot0's descent partly on robot1, and when robot0 runs ahead the command stays high: at 1.5 to 0 cm above the handle the target states have a command of 1.6-1.8 against 1.2-1.4 in training. With the saved edit the command on those states drops to 0.56-0.79 and the predicted next speed falls from 0.26-0.28 to 0.20-0.25 rad/s, which helps but is still well above the training 0.13-0.16. The remaining cause is joint 1's cruise during the reach: its command sits near 3.3, the clip swallows the velocity term, and robot0 keeps descending at 0.28 rad/s and gets ahead of robot1. To restore that cruise speed the part of the command above the clip limit has to be compressed inside the network, which needs a signal available before the last layer that tracks joint 1's command. I will test whether such a signal exists without fitting anything: an analytic linearisation of joint 1's output through layer 1 using each unit's average slope, read from the layer-0 activations. I will measure how well it tracks the true command across phases, and I will also list the pace of each joint in each phase under the saved edit to see whether joint 1 in the reach is the only large deviation. A proxy that separates the plateau (command above 2.5) from the near-limit range reliably would make a soft clip of joint 1's command feasible with one more unit.

```python
# per-joint, per-phase pace under the saved edit (steady speed for issued commands vs training)
ve_all = np.minimum(kappa(C_DAMP, S_GAIN) * np.abs(rab_tr[:, :7]), VCAP); vt_all = VTR * np.minimum(np.abs(r_tr), 1.0)
print('pace by joint (columns 0-6) under the saved edit:')
for nm, m in phases_def:
    print('  %-15s' % nm, np.round(ve_all[m].sum(0) / vt_all[m].sum(0), 2), ' share of joint-steps with |raw|>2:', np.round((np.abs(r_tr[m]) > 2).mean(0), 2))

# analytic linear proxies of robot0 arm commands from layer-0 activations (no fitting):
# raw_j ~ b2_j + sum_u W2[j,u] * ( m1_u + dbar_u * (pre1_u - mean pre1_u) ), with dbar_u the unit's average slope on training states
W0o, b0o, W1o, b1o, W2o, b2o = [W_orig[k] for k in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']]
pre1_tr = h0_tr @ W1o.T + b1o
dbar = (1 - h1_tr ** 2).mean(0); pre1_mean = pre1_tr.mean(0); m1v = h1_tr.mean(0)
def proxy_from_h0(h0, rows, dslope):
    pre1 = h0 @ W1o.T + b1o
    return (m1v + dslope * (pre1 - pre1_mean)) @ W2o[rows].T + b2o[rows]
# variant 2: secant slope = regression-free ratio E[h1 * pre1 centred]/E[pre1 centred^2] is a fit, so not used; use instead slope at the mean pre-activation
dmid = 1 - np.tanh(pre1_mean) ** 2
for nm_, ds in [('average slope', dbar), ('slope at mean pre-activation', dmid)]:
    P_tr = proxy_from_h0(h0_tr, slice(0, 7), ds); P_tg = proxy_from_h0(h0_tg, slice(0, 7), ds)
    print('proxy (%s): corr with true raw per joint, train:' % nm_, np.round([np.corrcoef(P_tr[:, j], raw_tr[:, j])[0, 1] for j in range(7)], 3),
          ' target:', np.round([np.corrcoef(P_tg[:, j], raw_tg[:, j])[0, 1] for j in range(7)], 3))
P_tr = proxy_from_h0(h0_tr, slice(0, 7), dbar); P_tg = proxy_from_h0(h0_tg, slice(0, 7), dbar)
# calibration of the joint-1 proxy: proxy value by true-raw bin
print('joint 1: true raw bin | n | proxy median (10-90%) train | proxy median (10-90%) target')
for lo, hi in [(-3, -2), (-2, -1), (-1, 0), (0, 0.5), (0.5, 1), (1, 1.5), (1.5, 2), (2, 2.5), (2.5, 3), (3, 3.5), (3.5, 4.5)]:
    m1 = (raw_tr[:, 1] >= lo) & (raw_tr[:, 1] < hi); m2 = (raw_tg[:, 1] >= lo) & (raw_tg[:, 1] < hi)
    print('[%4.1f,%4.1f) | %5d | %.2f (%.2f..%.2f) | %s' % (lo, hi, m1.sum(), np.median(P_tr[m1, 1]), *np.percentile(P_tr[m1, 1], [10, 90]),
          ('%.2f (%.2f..%.2f) n=%d' % (np.median(P_tg[m2, 1]), *np.percentile(P_tg[m2, 1], [10, 90]), m2.sum())) if m2.sum() > 5 else 'n<6'))
print('range of the joint-1 proxy: train %.1f..%.1f ; true raw range %.1f..%.1f' % (P_tr[:, 1].min(), P_tr[:, 1].max(), raw_tr[:, 1].min(), raw_tr[:, 1].max()))
```