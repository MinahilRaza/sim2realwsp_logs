HYPOTHESIS: robot0's joint controller is underdamped in the target (fitted ζ≈0.6 vs ≈1.1 in training, same kp≈50; robot1 unchanged); the policy's learned velocity-damping terms are tuned for the critically damped arm and are too weak for robot0 in the target, so it overshoots and knocks/tilts the pot.

The finer scan gives ζ≈1.1–1.2 for both robots in training (the extra ~0.1 is presumably joint friction not in my model) and ζ≈0.60–0.65 for robot0 in the target at every stage of the episode, with kp≈50 in both — a consistent halving of the damping constant. Since the required feedback gain depends on the exact pair of damping ratios, I recompute the required c for several plausible (ζ_train, ζ_target) pairs from the discrete model to make sure c=2 is in the right range (over-damping slightly is preferable to under-damping, but I want to avoid a needlessly sluggish arm), then save the edit with the chosen c.

```python
def req_c(z_tr, z_tg, c0=0.0):
    Mtr = M_of(50,z_tr); Mtg = M_of(50,z_tg)
    # match velocity decay: Mtg11 + 0.05*Mtg10*(c0+c) = Mtr11 + 0.05*Mtr10*c0
    return (Mtr[1,1] + 0.05*Mtr[1,0]*c0 - Mtg[1,1] - 0.05*Mtg[1,0]*c0)/(0.05*Mtg[1,0])
for pair in [(1.0,0.5),(1.1,0.6),(1.15,0.62),(1.2,0.65),(1.0,0.6),(1.1,0.5)]:
    print(pair, " required c for c0=0: %.2f  c0=2: %.2f  c0=4: %.2f" % (req_c(*pair,0), req_c(*pair,2), req_c(*pair,4)),
          " | pulse disp train %.4f target(no fix) %.4f target(c=2) %.4f" % (pulse_disp(pair[0],0)[0], pulse_disp(pair[1],0)[0], pulse_disp(pair[1],2)[0]))
```