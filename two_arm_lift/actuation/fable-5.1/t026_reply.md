HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.6 vs ≈1.1, kp unchanged; robot1 unchanged); due to per-step target re-anchoring the arm responds ~1.7–1.8× more strongly per unit command, so under the policy's largely saturated approach commands robot0 runs too fast, overshoots and knocks/tilts the pot.

Holding the pot requires sustained robot0 commands of 0.5–0.8 (up to 1.0) on joints 2, 3, 5 (the policy must hold a static position offset against the load), so a global reduction of robot0's output rows would make the pot sag and is unsafe; I drop the row-scaling idea and rely on velocity feedback, choosing its gain so that the *realized* damping after clipping is in the model's ideal range (≈2–2.5 per rad/s). I now compute, for nominal c ∈ {2, 2.5, 3, 3.5}, the realized damping per rad/s on fast target approach states (and on braking states, where the pre-clip opposes the velocity), the maximum magnitude of the added term, and the model's stability margins; I'll pick the smallest c whose realized damping on braking states reaches the ideal range.

```python
O_t = tg['obs'].reshape(-1,119); X_t = normalize(O_t); P_t = np.concatenate([phase_of(tg['phases'][i]) for i in range(20)])
sel = P_t==0; pre_t = preclip_from_x(W, X_t[sel])[:,:7]; v_t = O_t[sel,40:47]; a_old = np.clip(pre_t,-1,1)
fast = np.abs(v_t)>0.12; brake = fast & (np.sign(pre_t)!=np.sign(v_t)); accel = fast & (np.sign(pre_t)==np.sign(v_t))
for c in [2.0,2.5,3.0,3.5,4.0]:
    Wc_ = build_damping(np.full(7,c), alpha=1.5)
    a_new = actions_from(Wc_, X_t[sel])[:,:7]; real = a_new - a_old
    eff_all = -np.sum(real[fast]*np.sign(v_t[fast]))/np.sum(np.abs(v_t[fast]))
    eff_brake = -np.sum(real[brake]*np.sign(v_t[brake]))/np.sum(np.abs(v_t[brake]))
    eff_acc = -np.sum(real[accel]*np.sign(v_t[accel]))/np.sum(np.abs(v_t[accel]))
    maxterm = (c/1.5)*np.tanh(np.tanh(1.5*0.5))
    print(f"c={c}: realized damping per rad/s: all fast {eff_all:.2f}, braking {eff_brake:.2f} (n={brake.sum()}), accelerating {eff_acc:.2f} (n={accel.sum()}); max |term| at 0.5 rad/s {maxterm:.2f}; model vdecay target j1/j3 {pulse_disp(0.6,0.06+c)[1]:+.2f}/{pulse_disp(0.6,4.21+c)[1]:+.2f}, train {pulse_disp(1.1,0.06+c)[1]:+.2f}/{pulse_disp(1.1,4.21+c)[1]:+.2f}")
```