HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. This miscalibrates the policy's joint_vel "keep open while moving" cue and turns its gripper hover loop into a delayed relay oscillation that closes the fingers above the carton. The saved edit (joint_vel ×1.4 + 0.1 s finger-position predictor) compensates without harming later phases.

The ep 15 case is benign. The extra close commands (steps 339–341) occur at the moment of release, where the original policy's open command was marginal (a7 −0.03 to −0.22) and the carton was still in the air at z ≈ 0.97. The edit simply holds a few steps longer, the same later-release effect seen in the carry probe, not a re-grasp after placement. Later, near the placed carton, both versions command full open. That covers lift/carry/release, so best_1 looks safe across phases. The other lever for "high" first closures would be a faster final descent, which is set by joint 1 (down, saturated) versus joint 3 (up). Target recordings show the original policy commands joint 1 less (0.84 vs 0.94) and joint 3 more (0.64 vs 0.57) than in train. I will check in the calibrated closure probe whether best_1 changes the descent rate between rel z 10 and 7.5 cm. Compare orig on the target plant, best_1 on the target plant, and orig on the train plant. A faster descent under best_1 would mean the recalibration also restores the arm's own coordination; no change would mean the hover loop is the only path it acts on.

```python
def descent_rate_probe(Wd, JM, d, fdkey):
    out = []
    for e in range(100):
        tr_ = closure_trace(Wd, e, JM, d, fdkey, MAPS100[e])
        relz = tr_[:, 3]; lat = tr_[:, 4]
        m = np.where((relz < 10) & (relz > 7.5) & (lat < 4))[0]
        if len(m) >= 3:
            out.append([np.diff(relz)[m[:-1]].mean(), len(m)])
    out = np.array(out)
    return np.median(out[:, 0]), np.median(out[:, 1]), len(out)
for nm_, Wd_, pl in [('orig target-plant', W, plants['tgK d2 (target)']), ('best_1 target-plant', QP_final, plants['tgK d2 (target)']),
                     ('orig train-plant', W, plants['trK d0 (train)']), ('best_1 train-plant', QP_final, plants['trK d0 (train)'])]:
    v_, n_, k_ = descent_rate_probe(Wd_, *pl)
    print('%-20s descent rate in relz 10->7.5: %.3f cm/step, median steps in window %.0f (n=%d)' % (nm_, v_, n_, k_))
print('recorded: train -0.245, target -0.082 cm/step (run 69)')
```