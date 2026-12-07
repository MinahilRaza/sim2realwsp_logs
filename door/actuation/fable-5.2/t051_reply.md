HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the handle is driven almost entirely by joint 1, which is already saturated, so the handle slows more than the arm's posture drifts, and the policy's posture-based schedule stops joint 1's push before the handle reaches the 1.2 rad that releases the latch.

The one-step identification works on the joints where the answer is known (joint 0 responds 0.88 to its own command, joint 5 0.86). It then shows three things. Joint 0's command back-drives joint 2 with coefficient -0.55. The handle responds to joint 1's command with about +1.1 (stable across folds, 1.06-1.14) and to joint 0's with about zero (0.02 overall, +0.33 early, -0.82 late). Joint 5's positive command slows the handle in every split (-0.16 to -0.89).

This undercuts my earlier fixed-load estimate, where most of the predicted gain came from scaling joint 0. That model let each joint move further independently, which the handle constraint does not allow. So I now expect the saved edit to help mainly through joint 1 staying saturated longer, and I need to understand the back-off itself.

I will attribute the decline of joint 1's pre-clip command along the failing target episodes, from the late turn to the stall, to the individual observation inputs by summing finite-difference sensitivities times input changes step by step. If the decline is carried by a few posture inputs, an input-side correction may exist. If it is spread widely, the practical lever is how strongly row 1 acts.

```python
def preclip(W, o): return policy_forward(W, o)[5]

def attribute(W, o_seq, out_idx, eps_n=1e-3):
    """sum over steps of (d out / d x_i at the step midpoint) * (change of normalised input i); finite differences, no autograd"""
    xs = normalize(o_seq)                                   # [T, 64] normalised + clipped
    sig_ = np.sqrt(NORM['obs_var'] + NORM['epsilon']); mu_ = NORM['obs_mean']
    contrib = np.zeros(64)
    for t in range(len(o_seq) - 1):
        xm = 0.5 * (xs[t] + xs[t + 1]); dx = xs[t + 1] - xs[t]
        Xp = np.repeat(xm[None], 64, 0) + eps_n * np.eye(64); Xm_ = np.repeat(xm[None], 64, 0) - eps_n * np.eye(64)
        op = preclip(W, Xp * sig_ + mu_)[:, out_idx]; om = preclip(W, Xm_ * sig_ + mu_)[:, out_idx]
        contrib += (op - om) / (2 * eps_n) * dx
    return contrib

field_names = list(OBS_FIELDS.keys())
tot = np.zeros(64); totals = []
for e in fail_specific:
    o = obs_t[e]
    t0 = cross(o[:, 15], 0.70); t1 = min(t0 + 110, 499)      # from q1 = 0.70 (still pushing) into the stall
    c = attribute(W_orig, o[t0:t1 + 1], 1)
    a_start = preclip(W_orig, o[t0 - 4:t0 + 5])[:, 1].mean(); a_end = preclip(W_orig, o[t1 - 4:t1 + 1])[:, 1].mean()
    totals.append((e, t0, t1, a_start, a_end, c.sum()))
    tot += c
tot /= len(fail_specific)
print("episode, t(q1=0.7), t_end, pre-clip a1 at start (9-step mean), at end, attributed sum:")
for r_ in totals: print("  ", r_[0], r_[1], r_[2], np.round(r_[3:], 2))
print("\nmean attribution of the change in pre-clip a1, by observation field:")
for nm_ in field_names:
    sl_ = OBS_FIELDS[nm_]; v_ = tot[sl_]
    print(f"  {nm_:18s} total {v_.sum():+.3f}   per element {np.round(v_, 2)}")
```