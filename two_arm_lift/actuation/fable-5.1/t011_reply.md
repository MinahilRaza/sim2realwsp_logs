HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.5 vs 1); the policy's learned velocity-damping terms (which re-anchor targets against momentum) are tuned for the critically damped arm and are ~2 action-units/(rad/s) too weak for the target, so robot0 overshoots and knocks/tilts the pot.

The discrete model says an extra ≈1.5–2.5 action units per rad/s of velocity feedback per robot0 joint would restore the training-like velocity decay (0.45/step) and pulse displacement (≈0.008 rad) while remaining stable up to c≈3. The policy already reads robot0_joint_vel with the right sign on most joints, so the most natural edit is to make it read those inputs more strongly: scale W0 columns 40–46 by a factor s. I'll test s ∈ {1.5, 2, 2.5, 3} by counterfactual forward passes: the new effective slopes da_j/dv_j (should rise toward c0+2), the mean change of actions on training states (should be modest, as damping is small when velocities are small), and the sign of the change on fast-moving target states (should oppose the velocity). A result in which the slopes scale as hoped but training-state actions change little would support this edit; large collateral changes (e.g. to gripper or robot1 actions) would argue for the explicit-pathway alternative.

```python
def scaled_W(s, cols=slice(40,47)):
    W2_ = {k: load_original(k).copy() for k in NAMES}
    W2_['W0'][:,cols] *= s
    return W2_
def diag_slopes(Wc, X, delta=1.0):
    base = preclip_from_x(Wc, X); S = np.zeros((16,7))
    for j in range(7):
        xp = X.copy(); xp[:,40+j]+=delta; xm = X.copy(); xm[:,40+j]-=delta
        S[:,j] = ((preclip_from_x(Wc,xp)-preclip_from_x(Wc,xm))/(2*delta)).mean(0)
    return S
Xs = xs[idx]
a_orig = np.clip(preclip_from_x(W, Xs), -1, 1)
xt = normalize(tg['obs'].reshape(-1,119)); at_orig = np.clip(preclip_from_x(W, xt),-1,1)
vt = tg['obs'].reshape(-1,119)[:,40:47]
for s in [1.0, 1.5, 2.0, 2.5, 3.0]:
    Wc = scaled_W(s); S = diag_slopes(Wc, Xs)
    a_new = np.clip(preclip_from_x(Wc, Xs),-1,1); da = a_new - a_orig
    at_new = np.clip(preclip_from_x(Wc, xt),-1,1); dat = at_new - at_orig
    # correlation of action change with velocity on target states (should be negative)
    corr = [np.corrcoef(dat[:,j], vt[:,j])[0,1] for j in range(7)]
    print(f"s={s}: diag slopes/(rad/s) {(np.diag(S[:7])/np.sqrt(NORM['obs_var'][40:47])).round(2)}")
    print(f"   train |da| mean per action: {np.abs(da).mean(0).round(3)}")
    print(f"   target |da| mean per action: {np.abs(dat).mean(0).round(3)}  corr(da_j,v_j): {np.round(corr,2)}")
```