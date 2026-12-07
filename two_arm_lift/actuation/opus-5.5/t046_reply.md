HYPOTHESIS: Robot0's joint damping is about halved in the target environment, so robot0 moves too fast and overshoots, which disturbs the pot during the approach, the grasp and the hold.

The kernel still holds my earlier tools, including `model_rollout` (a closed-loop forward model in which the policy drives a fitted joint-impedance plant with a chosen damping) and `eval_cand`, which produced the 8-step closed-loop numbers in my notes. To reuse them correctly for the robustness test I need to see exactly what they compute. I will print the source of `eval_cand`, `model_rollout`, `mdist_qv` and `build_A`. This run is a tooling check, so it cannot confirm or refute the hypothesis.

```python
for f in [eval_cand, model_rollout, mdist_qv, build_A]:
    src = inspect.getsource(f)
    print(src[:2500]); print('-----')
```