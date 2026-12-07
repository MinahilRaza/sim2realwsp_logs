HYPOTHESIS: unknown. Target failures cluster at the grasp/lift stage: grasp is late or missing, and lift fails after a grasp. That suggests a difference in gripper or finger behaviour, object properties, or arm dynamics.

Matched seeds show the target episodes that fail either never grasp, as in seeds 8 and 20, or grasp much later, as in seed 2 (179 vs 53) and seed 31 (366 vs 59). Several grasp and then never lift or carry. Successful target episodes look close to training, sometimes with a short delay. Next I will compare step-0 observations for matched seeds to check whether the initial state and observation pipeline are identical. Then I will follow per-step divergence of the observations and actions to see which observed quantity departs first. If step 0 matches and the arm trajectories split only after the gripper closes, that points to gripper or object dynamics. If the arm already moves differently under the same actions, that points to arm dynamics or the controller.

```python
tro = tr['obs'][seeds]; tgo = tg['obs']; tra = tr['actions'][seeds]; tga = tg['actions']
fields = {str(k): OBS_FIELDS[k] for k in OBS_FIELDS}
print(fields)
d0 = np.abs(tro[:,0]-tgo[:,0])
for k,s in fields.items():
    print(k, d0[:,s].max().round(6))
# first step of divergence in actions / obs
for e in range(20):
    da = np.abs(tra[e]-tga[e]).max(1)
    do = np.abs(tro[e]-tgo[e]).max(1)
    fa = np.argmax(da>1e-4) if (da>1e-4).any() else -1
    fo = np.argmax(do>1e-4) if (do>1e-4).any() else -1
    print(seeds[e], 'first act diverge', fa, 'first obs diverge', fo,
          'fields', [k for k,s in fields.items() if np.abs(tro[e,fo,s]-tgo[e,fo,s]).max()>1e-4] if fo>=0 else None)
```