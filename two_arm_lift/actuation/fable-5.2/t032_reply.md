HYPOTHESIS: Robot0's joint controller has about half its damping in the target environment; the policy keeps the two arms in step by issuing commands at or beyond the clip limit and relying on the damping-limited speed, so a faster robot0 gets ahead of robot1, strikes its handle while its descent command is still saturated, lifts its side faster and oscillates in the hold.

The worst-phase ranking is no better than the phase-balanced one in any phase (reach 0.066 against 0.049, hold 0.073 against 0.071), so the real choice is between the all-states set (reach 0.090, approach and lift 0.069, hold 0.056 rms on executed actions) and the phase-balanced set (0.049, 0.068, 0.071). Either way the sixteen freed units cost about 0.06-0.07 rms, and roughly half of that comes from the seven layer-0 units that carry the joint velocities. Since the analytic linearisation worked well for layer 1, I will test whether the same idea can remove the layer-0 cost: the velocity inputs might be read back from the existing layer-0 activations with a decoder computed from the first-layer weights and the units' average slopes alone (a left inverse of the layer's linearised map, no fitting to data), in which case no layer-0 unit would have to be freed. This only works if the decoded velocity is accurate, because any decoding error is multiplied by the velocity term. I will measure the decoder's error against the true robot0 joint velocities on training and target states, per joint, as a slope and a residual in rad/s. If the residual is well below 0.005 rad/s with a slope near 1, the decoder is the cheaper route; if not, I keep the dedicated layer-0 units and take the phase-balanced set.

```python
# analytic decoder of the normalised velocity inputs from layer-0 activations (weights + average slopes only)
x_tr = normalize(O_tr); x_tg = normalize(O_tg)
pre0_tr = x_tr @ W0o.T + b0o
d0bar = (1 - h0_tr ** 2).mean(0)                         # average slope of each layer-0 unit
h0bar = h0_tr.mean(0); xbar = x_tr.mean(0)
M0 = d0bar[:, None] * W0o                                # linearised map from inputs to layer-0 activations [256,119]
Dec = np.linalg.pinv(M0)                                 # left inverse [119,256]
print('condition of the linearised first layer: singular values max %.2f min %.4f' % (np.linalg.svd(M0, compute_uv=False).max(), np.linalg.svd(M0, compute_uv=False).min()))
xhat_tr = (h0_tr - h0bar) @ Dec[40:47].T + xbar[40:47]
xhat_tg = (h0_tg - h0bar) @ Dec[40:47].T + xbar[40:47]
print('joint | decoder weight norm | train: slope, corr, residual rms (rad/s) | target: slope, corr, residual rms (rad/s)')
for j in range(7):
    vt_ = x_tr[:, 40 + j]; vh = xhat_tr[:, j]; vt2 = x_tg[:, 40 + j]; vh2 = xhat_tg[:, j]
    sl1 = np.polyfit(vt_, vh, 1)[0]; sl2 = np.polyfit(vt2, vh2, 1)[0]
    print('  %d   | %.2f | %.2f %.3f %.4f | %.2f %.3f %.4f' % (j, np.linalg.norm(Dec[40 + j]), sl1, np.corrcoef(vt_, vh)[0, 1], np.sqrt(((vh - vt_) ** 2).mean()) * std[40 + j],
          sl2, np.corrcoef(vt2, vh2)[0, 1], np.sqrt(((vh2 - vt2) ** 2).mean()) * std[40 + j]))
print('for scale: velocity term 2.86-3.93 per rad/s, so a residual of 0.01 rad/s is 0.03-0.04 command units; rms robot0 joint speed in training %.3f rad/s' % np.sqrt((O_tr[:, 40:47] ** 2).mean()))
```