HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold; a residual weak bin (robot1, yaw ≥ 40°) comes from the wider body under its outer finger.

The generator reproduces the recorded starts to 0.1 mm, and the out-of-sample result changes my choice between the two candidates. On 600 fresh target starts the original scores 0.223 / 0.477 / 0.127 (r0 / r1 / both), `best_1` 0.830 / 0.772 / 0.620 and `best_2` 0.817 / 0.727 / 0.577. `best_1` is also ahead on fresh training starts (both 0.682 vs 0.657; original 0.673) and under wider conditions (0.470 vs 0.430; original 0.133). The gap is concentrated in robot1 at yaw −40..−20 (0.85 vs 0.61), so the small edge `best_2` showed on the original 100 starts was noise. `best_1` is also the candidate with one stated rule for both robots (strength equals the median early descent drive, averaged over training and target approaches), so I intend to switch the submission to it. Before doing so I will document how sensitive the result is to each strength on a second fresh set, with the rule-based values in the middle of the range. I am not looking for the best-scoring value. I want to confirm the rule-based strengths sit on a plateau rather than a narrow peak, because a narrow peak would mean the predictor's small errors could matter a lot.

```python
import numpy as np
o_f2, yaw_f2 = fresh_states(400, 21, db=0.014)       # fresh target starts, new seed
o_f2r, yaw_f2r = fresh_states(400, 21, db=0.0)       # same draws on the training pot
def score_gam(g0_, g1_):
    Wx_ = edit_shoulder_dir(W_B, d_B, mref_B, {0: g0_, 1: g1_})
    cT, ndT = eval_states(Wx_, o_f2, 0.084); cR, ndR = eval_states(Wx_, o_f2r, 0.07)
    return cT, ndT, cR, ndR
print('rule-based strengths: r0 3.03 (mean of train 3.26 / target 2.81 medians), r1 1.97 (mean of train 2.26 / target 1.67 medians)')
print('--- robot0 strength varied, robot1 fixed at 1.97 (n=400 fresh starts per environment)')
SENS = {}
for g0_ in [2.2, 2.58, 2.81, 3.03, 3.26, 3.5, 3.9]:
    cT, ndT, cR, ndR = score_gam(g0_, gamB[1] if abs(g0_ - 3.03) > 1e-9 else gamB[1])
    SENS[('g0', g0_)] = (cT, cR)
    print(f'   gamma0 {g0_:.2f}: TARGET r0 {cT[0].mean():.3f} r1 {cT[1].mean():.3f} both {(cT[0] & cT[1]).mean():.3f} not-down {ndT[0]:.3f} | TRAIN r0 {cR[0].mean():.3f} r1 {cR[1].mean():.3f} both {(cR[0] & cR[1]).mean():.3f} not-down {ndR[0]:.3f}')
print('--- robot1 strength varied, robot0 fixed at 3.03')
for g1_ in [1.0, 1.41, 1.67, 1.97, 2.26, 2.6, 3.0]:
    cT, ndT, cR, ndR = score_gam(gamB[0], g1_)
    SENS[('g1', g1_)] = (cT, cR)
    print(f'   gamma1 {g1_:.2f}: TARGET r0 {cT[0].mean():.3f} r1 {cT[1].mean():.3f} both {(cT[0] & cT[1]).mean():.3f} not-down {ndT[1]:.3f} | TRAIN r0 {cR[0].mean():.3f} r1 {cR[1].mean():.3f} both {(cR[0] & cR[1]).mean():.3f} not-down {ndR[1]:.3f}')
cT0, _ = eval_states(W_orig, o_f2, 0.084); cR0, _ = eval_states(W_orig, o_f2r, 0.07)
print(f'   original     : TARGET r0 {cT0[0].mean():.3f} r1 {cT0[1].mean():.3f} both {(cT0[0] & cT0[1]).mean():.3f} | TRAIN r0 {cR0[0].mean():.3f} r1 {cR0[1].mean():.3f} both {(cR0[0] & cR0[1]).mean():.3f}')
```