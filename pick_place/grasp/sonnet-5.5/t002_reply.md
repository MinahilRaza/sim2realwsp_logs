HYPOTHESIS: unknown. Most target failures (8 of 10) never grasp the carton; two grasp, lift and carry but never place, so the difference likely affects reaching or grasping.

Every target failure except seed 22 succeeded in training from the same initial state, so the environment change breaks episodes that normally work. The 8 non-grasp failures (0, 3, 9, 10, 14, 18, 21, 22) stall before or at grasp. Seeds 4 and 17 lift and carry but never place.

Matched episodes start from the same state, so I'll find the first step at which target and training observations diverge, and which fields diverge first.
- An immediate difference at step 0 would point to an observation change, e.g. an offset or noise.
- Divergence in joint positions from step 1 under similar actions would point to a dynamics or actuator change.
- Divergence only once the hand nears the carton would point to an object property: mass, friction, size or position.

```python
obs_t, act_t = tg['obs'], tg['actions']
obs_r, act_r = tr['obs'][tg['seed']], tr['actions'][tg['seed']]
names = list(OBS_FIELDS.keys())
# step-0 diff per field
d0 = np.abs(obs_t[:,0]-obs_r[:,0])
for n,sl in OBS_FIELDS.items():
    print(n, 'step0 max diff', d0[:,sl].max().round(5))
# first step where obs differ notably, and which fields
for i,s in enumerate(tg['seed']):
    diff = np.abs(obs_t[i]-obs_r[i]).max(1)
    first = np.argmax(diff>1e-4) if (diff>1e-4).any() else -1
    adiff = np.abs(act_t[i]-act_r[i]).max(1)
    firsta = np.argmax(adiff>1e-4) if (adiff>1e-4).any() else -1
    fd = np.abs(obs_t[i,first]-obs_r[i,first]) if first>=0 else None
    top = [ (names[[k for k,(n,sl) in enumerate(OBS_FIELDS.items()) if sl.start<=j<sl.stop][0]], j, round(float(fd[j]),4)) for j in np.argsort(-fd)[:4]] if first>=0 else None
    print(s, 'first obs diff step', first, 'first act diff', firsta, top)
```