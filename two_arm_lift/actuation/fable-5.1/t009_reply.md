HYPOTHESIS: robot0's joint controller in the target is underdamped (ζ≈0.5–0.7 at kp=50, confirmed by one-step prediction errors: joint-0 velocity error 0.011 at ζ=0.5 vs 0.022 at ζ=1 in target, reverse in training; robot1 unchanged), so robot0's arm carries momentum and overshoots, knocking/tilting the pot and failing to hold its handle.

The model is confirmed on the full data. Now I need to know how the policy reads robot0's joint velocities, because adding damping through what the policy reads is the most natural fix: the normalisation std for joint velocities is only 0.05 rad/s, so normalised velocity inputs reach ±10 and may be clipped at clip_obs — I'll check NORM, the distribution of the normalised velocity inputs, and measure by finite-difference counterfactuals (perturbing x_{40+j} by ±1 on recorded states) how the pre-clip robot0 actions respond to each robot0 joint velocity. A negative diagonal response (a_j falls when v_j rises) means the policy already implements damping that can be strengthened; a weak/positive response means I must build the damping pathway differently.

```python
print({k:(np.asarray(v).shape if np.ndim(v) else v) for k,v in NORM.items()})
print("clip_obs", NORM.get('clip_obs'), "eps", NORM.get('epsilon'))
xs = normalize(tr['obs'].reshape(-1,119))
print("robot0 vel normalized: mean", xs[:,40:47].mean(0).round(2), " std", xs[:,40:47].std(0).round(2), " frac |x|>=clip:", (np.abs(xs[:,40:47])>=NORM['clip_obs']-1e-6).mean(0).round(3))
print("robot0 acc normalized: std", xs[:,47:54].std(0).round(2), " frac clipped", (np.abs(xs[:,47:54])>=NORM['clip_obs']-1e-6).mean(0).round(3))
print("raw vel mean/std:", NORM['obs_mean'][40:47].round(3), np.sqrt(NORM['obs_var'][40:47]).round(3))
# finite-difference sensitivity of pre-clip output to normalized velocity inputs
rng = np.random.default_rng(0)
idx = rng.choice(xs.shape[0], 4000, replace=False)
def preclip_from_x(W, x):
    h0 = np.tanh(x@W['W0'].T + W['b0']); h1 = np.tanh(h0@W['W1'].T + W['b1']); return h1@W['W2'].T + W['b2']
base = preclip_from_x(W, xs[idx])
S = np.zeros((16,7)); delta=1.0
for j in range(7):
    xp = xs[idx].copy(); xp[:,40+j]+=delta; xm = xs[idx].copy(); xm[:,40+j]-=delta
    S[:,j] = ((preclip_from_x(W,xp)-preclip_from_x(W,xm))/(2*delta)).mean(0)
print("mean d(preclip a_i)/d(x_v0_j)  rows=actions 0..7, cols=robot0 joint j")
print(S[:8].round(3))
print("robot1 actions response to robot0 vel:"); print(S[8:].round(3))
# per-joint diagonal in physical units: d a_j / d v_j (rad/s)
print("diag d a_j/d v_j [per rad/s]:", (np.diag(S[:7])/np.sqrt(NORM['obs_var'][40:47])).round(2))
```