HYPOTHESIS: unknown

The target success rate is 70% (14 of 20), against 94% in training. Returns are also lower for successes, for example episode 0 scores 232 vs 358 and episode 16 scores 188 vs 363, so the target policy is slower or less reliable even when it succeeds. I'll compare matched episodes: first-step observations (are the initial states the same?), then how the observation and action distributions drift over time, field by field. I'll also read edit_rules.json.

```python
print(open('/data/edit_rules.json').read()[:2000])
O_tr, O_tg = tr['obs'][:20], tg['obs']
A_tr, A_tg = tr['actions'][:20], tg['actions']
names = np.concatenate([[f"{k}[{i}]" for i in range(s.stop-s.start)] for k,s in OBS_FIELDS.items()])
# initial obs difference
d0 = np.abs(O_tr[:,0]-O_tg[:,0]).max(0)
print("max init diff per field:", {k: float(d0[s].max()) for k,s in OBS_FIELDS.items()})
# time-averaged differences over steps, per field (std-normalised)
sd = np.sqrt(NORM['obs_var']) if isinstance(NORM, dict) and 'obs_var' in NORM else O_tr.reshape(-1,64).std(0)
for t0,t1 in [(0,5),(5,20),(20,60),(60,150)]:
    dm = (O_tg[:,t0:t1]-O_tr[:,t0:t1]).mean((0,1))/ (O_tr.reshape(-1,64).std(0)+1e-9)
    top = np.argsort(-np.abs(dm))[:8]
    print(t0,t1,[(names[i], round(float(dm[i]),2)) for i in top])
print("action diffs:")
for t0,t1 in [(0,5),(5,20),(20,60),(60,150)]:
    print(t0,t1,(A_tg[:,t0:t1]-A_tr[:,t0:t1]).mean((0,1)).round(3))
```