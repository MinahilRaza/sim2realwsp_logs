HYPOTHESIS: unknown (target phases are reached much later — grasp median 140 vs 74 — so something slows or displaces the reach/grasp; the cause is not yet identified)

The target success is 55% (11/20) vs 86% in training, and all phases are delayed by roughly 60–100 steps, with lift reached in only 60% of target episodes. I will now compare matched episodes 0–19 step by step: find the first step at which observations and actions diverge, and which observation fields diverge first. If the environment differs in dynamics (e.g. the arm responding differently to the same action), joint positions/velocities should drift from the training trajectory right after the first action; if the object differs (mass, friction, size), the divergence should appear at grasp/lift.

```python
E=20
obs_tr, obs_tg = tr['obs'][:E], tg['obs'][:E]
act_tr, act_tg = tr['actions'][:E], tg['actions'][:E]
names = list(OBS_FIELDS.keys())
def field_of(i):
    for n,s in OBS_FIELDS.items():
        if s.start<=i<s.stop: return n
for e in range(E):
    d = np.abs(obs_tr[e]-obs_tg[e])
    da = np.abs(act_tr[e]-act_tg[e])
    first_obs = np.argmax(d.max(1)>1e-6) if (d.max(1)>1e-6).any() else -1
    first_act = np.argmax(da.max(1)>1e-6) if (da.max(1)>1e-6).any() else -1
    # which fields differ at first_obs
    fo = [field_of(i) for i in np.where(d[first_obs]>1e-6)[0]] if first_obs>=0 else []
    print(e, 'succ tr/tg', int(tr['success'][e]), int(tg['success'][e]), 'first obs diff step', first_obs, 'first act diff', first_act, sorted(set(fo)))
# initial obs identical?
print('init obs max diff', np.abs(obs_tr[:,0]-obs_tg[:,0]).max())
```