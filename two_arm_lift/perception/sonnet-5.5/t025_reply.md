HYPOTHESIS: the target's pot-position sensor adds a constant +9.8 mm world-x bias plus σ ≈ 2.85 mm white noise to the five pot-derived position fields. The bias is the harmful part (systematic hand mislocation, so robot0 fails to grasp). The noise is benign once the bias is removed.

With Fix A, the white noise alone never flips a gripper command (0 sign flips in any phase, |Δa7| > 0.2 in only 0.05% of grasp-phase steps) and moves arm actions by more than 0.2 in under 0.5% of steps (99.9th percentile 0.2–0.27). So the residual noise response is small and zero-mean, comparable to perturbations the policy already rejects (its 0.02 rad initial joint noise). Fix A therefore looks sufficient. Next I will compare it with a fundamentally different alternative. Fix B is an output-side compensation: subtract from b2 the policy's average output shift caused by the bias (a linearised, state-independent action correction). I will score both, plus a miscalibrated Fix A (bias ±30%), in both environments using the synthetic-target and clean-training observation sets. If Fix B leaves a large state-dependent residual, that confirms the input-side calibration is the right level.

```python
x0 = normalize(Otr_flat)
def outputs(Wx, O):
    return policy_forward(Wx, O)[-1]   # pre-clip? check
o_clean = policy_forward(W_orig, Otr_flat)
print('policy_forward returns', len(o_clean), [np.shape(z) for z in o_clean])
```