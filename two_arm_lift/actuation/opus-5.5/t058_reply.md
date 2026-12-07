HYPOTHESIS: Robot0's joint damping in the target environment is about half the training value, so robot0 moves too fast and overshoots, disturbing the pot during reach, grasp and hold.

This was another clobbered global, this time my own doing: in runs 43 and 54 I reused `T` as a step-index array, but `plant_mismatch` expects `T` to be the 0.05 s control period. Before rerunning I will print the source of `plant_mismatch` and `mismatch_parts`, so I can see which other globals they use. I will restore `T = 0.05` and run the comparison table from the previous reply. To avoid further collisions I will use distinct variable names from now on.

```python
print(inspect.getsource(plant_mismatch)[:1800])
T = 0.05
cmp = {'orig': W, 'C s0.87 (gain)': build_C(0.87), 'C s0.50 (gain)': build_C(0.5),
       'B vel-in x1.5': build_B(1.5), 'A s.87 K2': A_, 'A s1 K2': A1}
for nm_, Wx_ in cmp.items():
    eval_cand(Wx_, nm_)
```