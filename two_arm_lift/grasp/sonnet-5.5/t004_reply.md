HYPOTHESIS: The target environment differs from the very first step (before any contact), so the change is probably in arm dynamics or actuation (e.g. control gain, joint damping or action scaling), not only in the pot or grip.

Every matched target/training pair has identical observations at step 0 and identical actions at step 0. Observations already differ by more than 0.01 after the first step. A contact-only change cannot do that, because at step 1 the arms are still far from the pot. I will break the step-1 difference down by observation field, check whether the pot itself moved, and compare the joint displacement per unit action in both environments. If the joints move by a different amount for the same command, the actuation is different; if the pot moves, the pot or its physics changed.

```python
fields = list(OBS_FIELDS.keys())
for i in [0,1,11,65]:
    s = seeds[i]
    print('seed', s, 'act0 equal', np.abs(tg['actions'][i,0]-tr['actions'][s,0]).max())
    for t in [1,2,5]:
        d = tg['obs'][i,t]-tr['obs'][s,t]
        print(' t',t, {f: np.abs(d[OBS_FIELDS[f]]).max().round(4) for f in fields if np.abs(d[OBS_FIELDS[f]]).max()>1e-4})
```