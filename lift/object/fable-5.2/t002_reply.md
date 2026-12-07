HYPOTHESIS: unknown — the target environment lowers the lift height by about 1 cm and makes the cube drop or slip in several episodes, but the physical cause is not identified yet.

The first comparison shows a modest gap: 85% target success against 91% in training, with a mean return of 366 against 395. Three things stand out. The maximum cube height is lower in the target in nearly every matched episode (about 0.856 against 0.866 m). Several target episodes lose the cube after lifting it (episodes 1, 3, 10 and 15 have far fewer lifted steps). And the initial observations already differ by 3-4 mm even though the initial states are the same. That last point suggests either an observation offset or a physical change visible at step 0. Next I will check which observation fields differ at step 0 and over the episode, and compare the steady-state held phase (cube height, gripper finger positions, joint positions, actions) between the environments. A constant offset in one field would point to a sensor change; different finger openings or arm sag while holding would point to a change in cube mass, friction or gripper strength.

```python
names = list(OBS_FIELDS.keys())
def fld(i):
    for n, s in OBS_FIELDS.items():
        if s.start <= i < s.stop:
            return '%s[%d]' % (n, i - s.start)

otr, otg = tr['obs'][:20], tg['obs']
atr, atg = tr['actions'][:20], tg['actions']

# 1. step-0 differences per obs dim (mean over 20 matched episodes, and std)
d0 = otg[:, 0] - otr[:, 0]
print('STEP 0 differences target - train (mean, std, max abs) for dims with |mean|>1e-5:')
for i in range(60):
    if np.abs(d0[:, i]).max() > 1e-5:
        print('  %2d %-26s mean %+.5f std %.5f maxabs %.5f | train val mean %+.4f' % (i, fld(i), d0[:, i].mean(), d0[:, i].std(), np.abs(d0[:, i]).max(), otr[:, 0, i].mean()))

# 2. step 1..5 differences to see dynamics divergence
for t in [1, 2, 3, 5, 10, 20]:
    d = otg[:, t] - otr[:, t]
    top = np.argsort(-np.abs(d).mean(0))[:8]
    print('t=%d top diffs:' % t, [(fld(i), round(float(d[:, i].mean()), 4)) for i in top])

# 3. action differences at step 0
print('\naction step0 train:', atr[:, 0].mean(0))
print('action step0 target:', atg[:, 0].mean(0))
print('max abs action diff at step0:', np.abs(atr[:, 0] - atg[:, 0]).max())

# check recorded actions equal policy output on recorded obs
W = {n: load_original(n) for n in NAMES}
pa = policy_act(W, otg.reshape(-1, 60)).reshape(20, 500, 8)
print('policy_act vs recorded actions target maxabs:', np.abs(pa - atg).max())
pa2 = policy_act(W, tr['obs'].reshape(-1, 60)).reshape(100, 500, 8)
print('policy_act vs recorded actions train maxabs:', np.abs(pa2 - tr['actions']).max())
```