HYPOTHESIS: the arm and gripper dynamics are identical; the change must be in the door assembly (mass/damping/friction/latch or handle spring), yet the policy already deviates during the free approach, so some door-related observation must differ before contact.

Joint tracking ratios per joint are identical in both environments (free motion 0.149/0.148 etc.), and the first-step joint trajectories match to 4 decimals, so the arm controller and dynamics are unchanged; the 1e-4 acceleration differences are numerical. Since the policy is deterministic and still reaches later in the target (ep 7: step 102 vs 42) something in the observation must differ before contact. I'll now track, for ep 7 and ep 0, the full observation difference at steps 10–60 field by field, normalised by the policy's input scaling, to find which input drives the behavioural divergence before the hand touches the handle.

```python
names=list(OBS_FIELDS.keys())
def fieldname(j):
    for k,s in OBS_FIELDS.items():
        if s.start<=j<s.stop: return k
sd=np.sqrt(NORM['obs_var']+NORM['epsilon']) if isinstance(NORM,dict) else None
print(type(NORM), NORM.keys() if isinstance(NORM,dict) else NORM)
```