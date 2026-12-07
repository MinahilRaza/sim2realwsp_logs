HYPOTHESIS: The target environment changes the door mechanism rather than the robot or sensors — most likely a stiffer or more resistive handle (and possibly door hinge) — so the policy's handle push stalls at about 0.8-1.0 rad and the gripper slips off before the latch releases.

Run 2 shows the matched trajectories are bit-identical until steps 19-43, which is when the arm first approaches or touches the door, so free-space arm dynamics and observations are unchanged. After contact the target handle turns at a similar rate early on (0.4 rad by t=80) but stalls near 0.8-1.0 rad and then springs back to 0, while in training it reaches 1.57 rad by about t=180. In episodes where the handle did reach about 1.4-1.57 rad (0, 7, 19) the door opened partly or fully. I now want to find which observation field diverges first in each episode, and to characterise the handle's mechanical response: its speed and angle against the applied actions, and its free return when released. I will also check whether the arm actions during turning are saturated at ±1, since that decides whether "push harder" is even possible. A stiffer spring would show as a stall angle that scales with the push and a faster spring-back.

```python
names = []
for k, s in sl.items():
    n = s.stop - s.start
    names += [f'{k}[{j}]' for j in range(n)] if n > 1 else [k]
names = np.array(names)

print('first diverging fields per matched episode (threshold 1e-6):')
for i in range(20):
    dobs = np.abs(tg['obs'][i] - tr['obs'][i])
    t0 = np.argmax(dobs.max(axis=1) > 1e-6)
    idx = np.argsort(-dobs[t0])[:5]
    o = tg['obs'][i, t0]; o2 = tr['obs'][i, t0]
    print(f'ep {i:2d} t0={t0:3d} d_handle={np.linalg.norm(o[10:13]):.3f} top fields:',
          [(names[j], float(np.round(dobs[t0, j], 5))) for j in idx])

# look in detail at the step before divergence and after, for ep 0
i = 0
dobs = np.abs(tg['obs'][i] - tr['obs'][i])
t0 = np.argmax(dobs.max(axis=1) > 1e-6)
for t in range(t0 - 2, t0 + 6):
    print(t, 'tr handle %.5f hinge %.5f | tg handle %.5f hinge %.5f | tr h2e %s tg h2e %s' % (
        tr['obs'][i, t, 13], tr['obs'][i, t, 6], tg['obs'][i, t, 13], tg['obs'][i, t, 6],
        tr['obs'][i, t, 10:13], tg['obs'][i, t, 10:13]))
    print('    tr jacc', tr['obs'][i, t, 42:49], '\n    tg jacc', tg['obs'][i, t, 42:49])
```