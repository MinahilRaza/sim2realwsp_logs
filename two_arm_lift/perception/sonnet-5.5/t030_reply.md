HYPOTHESIS: the target's pot-position sensor adds a constant +9.8 mm world-x bias plus σ ≈ 2.85 mm white noise to the five pot-derived position fields. The policy servos the hands toward the biased handle estimate (systematic +x drift), which tips fragile episodes into robot0 grasp failure. Fix A cancels the bias inside the first layer and turns the policy's response on the drifted target states into a restoring one.

The closed-loop check supports Fix A. On the recorded target states (steps 5–30) the original policy's action deviation points along the accumulated joint drift (cosine +0.19 for robot0, +0.13 for robot1; only 37–40% restoring), so it sustains the drift. With Fix A the cosine turns negative (−0.22 / −0.32; 69–77% restoring), so it pushes the arms back toward the training trajectory. Fix B does so less (−0.14 / −0.24). Next I will save a copy of Fix A as the current best and update the notes. I will also localise which input pathways carry the bias effect, by applying the bias to each of the five fields separately and measuring the action shift. This is evidence for the report, and it tells me whether a partial calibration (e.g. only the relative gripper-to-handle fields) would capture most of the effect.

```python
import shutil
if os.path.exists('/work/best_1'): shutil.rmtree('/work/best_1')
shutil.copytree('/work/edited','/work/best_1'); print(os.listdir('/work/best_1'))
for nm in POSF:
    s = np.zeros(119); s[P[nm].start] = 0.0098
    o = policy_forward(W_orig, Otr_flat + s)[-1]
    sh = o - out_c
    print(f'{nm:22s} mean|output shift| r0 {np.abs(sh[:,0:8]).mean():.4f} r1 {np.abs(sh[:,8:16]).mean():.4f}  |mean shift| r0 {np.abs(sh[:,0:8].mean(0)).mean():.4f} r1 {np.abs(sh[:,8:16].mean(0)).mean():.4f}')
# partial fix: only relative fields
s = np.zeros(119); s[13]=0.0098/std[13]; s[16]=0.0098/std[16]
Wrel = dict(W_orig); Wrel['b0'] = W_orig['b0'] - W_orig['W0']@s
print('partial (g2h only)', score(Wrel))
```