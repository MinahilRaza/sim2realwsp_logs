HYPOTHESIS: unknown

Target success is 85% vs 91% in training on the recorded episodes, but several matched episodes show much lower returns in the target (ep0: 414→316, ep6: 411→209 fail, ep8: 378→319, ep15: 315→110 fail, ep16: 353→157 fail, ep18: 349→198). Initial observations are identical, so the environment difference must show up during the episode. I will now find, for each matched pair, the first step at which the observations diverge and which fields diverge, and whether the actions at that step were identical (same input → same action, so the divergence must come from dynamics), which will tell me what physical quantity behaves differently in the target.

```python
A_tr = tr['actions']; A_tg = tg['actions']
for i in range(20):
    d = np.abs(otr[i]-otg[i]).max(axis=1)
    t = np.argmax(d>1e-6)
    da = np.abs(A_tr[i]-A_tg[i]).max(axis=1); ta = np.argmax(da>1e-6)
    dd = np.abs(otr[i,t]-otg[i,t])
    fields = {k: dd[v].max().round(4) for k,v in OBS_FIELDS.items() if dd[v].max()>1e-6}
    print(f'ep{i} first obs div step {t} first act div step {ta} ret tr {tr["episode_return"][i]:.0f} tg {tg["episode_return"][i]:.0f}', fields)
```