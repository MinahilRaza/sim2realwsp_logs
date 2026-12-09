HYPOTHESIS: cause (1) velocity-feedback instability through the policy's high-pass velocity readout and the SDK follower's lag (fixed by B); cause (2) weak static error feedback leaving 3–7 cm offsets, mitigated by acting 1.5x more strongly on the fingertip error (err5 input columns ×1.5)

B+e1.5 keeps all stability properties (no speed violations) and tightens the holding margins: goal-3 final distance 0.048 → 0.037 m, 90th percentile over training-goal situations 0.045 → 0.035 m, and 49/50 training inits succeed (goal 0 remains at 0.06 m). Before adopting the error gain I check its robustness under adverse plant variants (latency 3, slower 0.3 s follower, unit velocity gain, different publish phase) and in the sim control with observation noise, on the 45-situation set. Confirmation: success and calm speeds comparable to B in all variants; a destabilization in any variant would make me fall back to a smaller gain (1.3) or to B alone.

```python
W_Be15 = cands3['B+e1.5']
t0=time.time()
for kw, tag in [(dict(plant='real', latency=3), 'real lat3'), (dict(plant='real', latency=2, duration=0.3), 'real lat2 dur0.3'),
                (dict(plant='real', latency=2, vel_gain=1.0, phase=2), 'real lat2 vg1 ph2'), (dict(plant='sim', obs_noise=1.0, seed=1), 'SIM noise')]:
    rb = run_batch(W_Be15, inits_rob, **kw); print(report2('B+e1.5 '+tag, rb), f"| dmin median {np.median(rb['dist'].min(0)):.3f}")
print("time %.0fs" % (time.time()-t0))
```