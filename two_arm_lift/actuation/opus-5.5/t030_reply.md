HYPOTHESIS: robot0's joint damping is halved in the target environment, so robot0 moves up to about 1.6x faster at the same command (discrete-time saturated top speed 0.258 vs 0.161 rad/s). It approaches its handle too fast and bumps the pot. Injecting the lost damping via a −K·v term with s·a (A) restores the motion where commands are not saturated; strongly saturated approaches keep part of the overspeed.

Training speeds are capped by the controller. Robot0's p99.9 joint speed is 0.14–0.16 rad/s, which matches the discrete-time steady speed for a = 1 under kd = 14.14 (0.05·γ/(1−δ) ≈ 0.161 rad/s). In the target, 4.8% of robot0 joint-steps exceed 0.18 rad/s, with peaks of 0.24–0.39. For approach states, A's predicted steady speed has median 0.143 (training 0.141). But 40% of joint-states would still exceed 0.18, vs 66% uncorrected. I worked out that a speed limiter cannot be steep: total velocity gain above about 6 per rad/s makes the 20 Hz loop oscillate. So it would mostly trade slower normal motion for a partial cap, and I set it aside for now. I will refine A instead, by reducing the cost of the 14 re-used units (they change the policy's local gains by 25–30%). I will look for near-duplicate units, whose input weight vectors (including bias) are almost parallel. Such a unit could be merged into its twin by adding its outgoing weights, which preserves the network's function, rather than frozen to a mean. Near-duplicates would allow an almost lossless edit; if none exist, I keep the importance-ranked choice and quantify the cost.

```python
def cos_sim_rows(Wm, bm):
    Z = np.hstack([Wm, bm[:,None]]).astype(float); n = np.linalg.norm(Z,axis=1,keepdims=True); Zn = Z/n
    C = Zn @ Zn.T; np.fill_diagonal(C, 0); return C, n.ravel()
C0, n0 = cos_sim_rows(W['W0'], W['b0']); C1, n1 = cos_sim_rows(W['W1'], W['b1'])
for lab_, C, n_ in [('layer0', C0, n0), ('layer1', C1, n1)]:
    iu = np.triu_indices(256, 1); vals = C[iu]
    top = np.argsort(-np.abs(vals))[:8]
    print(lab_, 'max |cos| between unit input vectors:', [(int(iu[0][t]), int(iu[1][t]), round(float(vals[t]),3), round(float(n_[iu[0][t]]),2), round(float(n_[iu[1][t]]),2)) for t in top])
# activation correlation (data) for most similar pairs, layer0 and layer1
xx, p0_, h0_, p1_, h1_, _ = policy_forward(W, S)
Ca0 = np.corrcoef(h0_.T); np.fill_diagonal(Ca0, 0); Ca1 = np.corrcoef(h1_.T); np.fill_diagonal(Ca1, 0)
print('max |activation corr| layer0: %.3f  layer1: %.3f' % (np.abs(Ca0).max(), np.abs(Ca1).max()))
print('number of layer1 unit pairs with |corr|>0.95:', int((np.abs(Ca1)>0.95).sum()/2), ' layer0:', int((np.abs(Ca0)>0.95).sum()/2))
```