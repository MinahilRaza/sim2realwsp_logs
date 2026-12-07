HYPOTHESIS: unknown. Many target episodes match their training twins almost exactly, so the change only matters in some situations (e.g. a later phase or particular initial states).

Target success in the 20 recorded episodes is 17/20 vs 19/20 for the same seeds in training. Most returns are identical to the decimal, so the dynamics are identical until some condition is met. Episodes 0, 6, 8, 15, 16 and 18 differ strongly. Next I will find the first step where target and training observations diverge in each episode. I will also check which observation fields diverge first and what the cube height, gripper and rewards look like around that point. A divergence that always starts at a particular phase (e.g. after grasp/lift, or near a certain position) would point to the nature of the change.

```python
Otr, Otg = tr['obs'], tg['obs']; Atr, Atg = tr['actions'], tg['actions']
fields = list(OBS_FIELDS.keys())
for i in range(20):
    d = np.abs(Otr[i]-Otg[i])
    dm = d.max(axis=1)
    idx = np.where(dm>1e-6)[0]
    t0 = idx[0] if len(idx) else None
    da = np.abs(Atr[i]-Atg[i]).max(axis=1); ia = np.where(da>1e-6)[0]
    ta = ia[0] if len(ia) else None
    s = f"{i:2d} first obs diff t={t0} first act diff t={ta}"
    if t0 is not None:
        f = [(k, d[t0, OBS_FIELDS[k]].max()) for k in fields]
        f = sorted(f, key=lambda z:-z[1])[:4]
        s += ' ' + str([(k, f'{v:.2e}') for k,v in f])
        s += f" cubez={Otr[i,t0,2]:.3f} grip={Otr[i,t0,56:58]}"
    print(s)
```