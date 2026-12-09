HYPOTHESIS: cause (1) velocity-feedback instability (policy's high-pass velocity readout + SDK follower lag), fixed by low-passing or down-scaling the velocity readout; cause (2) weak static error feedback leaves 3–7 cm offsets

All three candidates stay stable at latency 3 (0 cases above 0.2 m/s, same successes). Now the sim-control side: the edits must not degrade the behaviour the policy has in its training environment (approach from far, final distance, holding), so I run the sim-plant surrogate (2-step delay, reference generator, second-order PD joints, observation noise) on the 20 target inits + 25 training inits for the original and the three candidates and compare success, final distance and the minimum distance reached. Confirmation: candidates match or exceed the original's sim-control success without new oscillation; a candidate with worse final distances in the sim would be penalized for having removed useful damping/lead.

```python
t0=time.time()
for name in ['orig','B','A0.25','C0.5']:
    rb = run_batch(cands[name], inits_rob, plant='sim', obs_noise=1.0, seed=1)
    s=rb['success']; print(report2(name+' SIM', rb), f"| dmin median {np.median(rb['dist'].min(0)):.3f} | recorded train succ on these: {sum(bool(tr['success'][e]) for e in range(1,100,4))}/25")
print("time %.0fs" % (time.time()-t0))
```