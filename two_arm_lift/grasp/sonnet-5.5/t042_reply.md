HYPOTHESIS: In the target environment robot0's finger actuator is weaker and about 1.8x slower, so the policy reads the slow closing velocity as "closing almost done" and lifts robot0's arm before the fingers clamp; this produces missed or off-centre grasps that later slip.

The saved tensors are exactly A (W0/b0 differences are 0.0, W1, b1, W2, b2 untouched, and best_1 matches). The full-data equivalence check failed, however. The edited network differs from "original network fed 1.8x robot0 finger velocity" by up to 0.75 in training data and 0.97 in target data. The earlier 1e-7 figure must have come from a subset of states. The likely cause is the observation clipping that happens before W0. Where 1.8x the velocity would push the normalised input past clip_obs, the real feed would clip it, but the edited column scaling hands the first layer an unclipped value up to 1.8x larger than anything seen in training. This run locates those states: their normalised qvel values, phase, and how often they occur. That tells me whether the clip mismatch matters for the target (e.g. only finger snap transients) or needs a correction. I also correct the note I just wrote, which wrongly claimed exact equivalence on all observations.

```python
clip = float(NORM['clip_obs']); print("clip_obs", clip)
for c in cols: print("col", c, "mean", mean[c], "s", s[c], "offset (k-1)m/s", (k-1)*mean[c]/s[c])
res = {}
for nm, d in [('train', tr), ('target', tg)]:
    O = d['obs'].reshape(-1, 119); ph = d['phases'].reshape(-1, 6)
    xv = (O[:, 67:69] - mean[67:69]) / s[67:69]
    xs = k * xv + (k-1) * mean[67:69] / s[67:69]          # what edited W0 effectively sees (unclipped, from clipped? no: from raw x)
    xr = np.clip((k * O[:, 67:69] - mean[67:69]) / s[67:69], -clip, clip)  # what a real 1.8x feed would give
    xc = np.clip(xv, -clip, clip)
    xeff = k * xc + (k-1) * mean[67:69] / s[67:69]        # actual edited input (clip applied to original x first)
    mism = np.abs(xeff - xr).max(1)
    O2 = O.copy(); O2[:, 67:69] *= k
    err = np.abs(policy_act(We, O) - policy_act(W, O2)).max(1)
    bad = err > 1e-3
    print(f"\n{nm}: N={len(O)}  |x_orig|>clip frac {np.mean(np.abs(xv)>clip):.4f}  real-1.8x clipped frac {np.mean(np.abs((k*O[:,67:69]-mean[67:69])/s[67:69])>clip):.4f}")
    print(f"  states err>1e-3: {bad.sum()} ({bad.mean():.4f}); of which input mismatch>1e-6: {(mism[bad]>1e-6).mean() if bad.any() else 0:.2f}")
    print("  raw qvel percentiles r0 (m/s) p1/p50/p99:", np.percentile(O[:, 67], [1, 50, 99]).round(4), np.percentile(O[:, 68], [1, 50, 99]).round(4))
    print("  max |xeff| edited sees:", np.abs(xeff).max(0).round(2), " (clip", clip, ")")
    if bad.any():
        t = np.tile(np.arange(500), len(d['obs']))[bad]; e = np.repeat(np.arange(len(d['obs'])), 500)[bad]
        print("  bad states: time pct p10/50/90", np.percentile(t, [10, 50, 90]), " episodes", np.unique(e)[:20])
        print("  bad states phase shares (reach0,reach1,grasp0,grasp1,lift,succ):", ph[bad].mean(0).round(2))
        print("  bad states raw qvel r0 mean:", O[bad, 67:69].mean(0).round(4), " err p50/p90/max", np.percentile(err[bad], [50, 90, 100]).round(3))
    res[nm] = (O, xv, err, bad)
# correct the notes
txt = open('/work/notes.md').read()
txt = txt.replace("edited net == original net fed 1.8x robot0 finger qvel on all recorded obs. FINAL = A.",
 "BUT equivalence to 'original fed 1.8x qvel' NOT exact on all obs: max err train 0.75, target 0.97 (earlier 1e-7 was a subset).\n  Cause under investigation (run 42): obs clipping before W0 -> edited net sees unclipped 1.8x values.")
open('/work/notes.md', 'w').write(txt)
```