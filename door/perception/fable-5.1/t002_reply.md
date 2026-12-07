HYPOTHESIS: unknown

Target success is 14/20 (70%) vs 19/20 for the matched training episodes; failures in the target include episodes 5, 7, 12, 19 which succeeded in training, and several successes have lower returns (slower door opening). I will now compare matched episodes step by step: initial observations (to check whether door placement/handle position differs at t=0), and the time courses of handle distance, handle angle, hinge angle and gripper state. If the environment differs in the door (e.g. handle offset, door height), the initial observation will already differ; if it differs in dynamics (stiffer handle, heavier door, different latch), the initial states will be the same but the handle/hinge responses to the same actions will differ.

```python
F = OBS_FIELDS
def f(o, name): return o[..., F[name]]
# initial obs differences in matched episodes
o_tr = tr['obs'][:20]; o_tg = tg['obs']
d0 = o_tg[:,0,:] - o_tr[:,0,:]
print("max |diff| in initial obs per field:")
for k,s in F.items():
    print(f"{k:18s}", np.abs(d0[:, s]).max(axis=0))
print("initial door_pos train", o_tr[:3,0,F['door_pos']]); print("initial door_pos target", o_tg[:3,0,F['door_pos']])
print("initial handle_pos train", o_tr[:3,0,F['handle_pos']]); print("initial handle_pos target", o_tg[:3,0,F['handle_pos']])
print("initial eef_pos train", o_tr[:3,0,F['eef_pos']]); print("initial eef_pos target", o_tg[:3,0,F['eef_pos']])
```