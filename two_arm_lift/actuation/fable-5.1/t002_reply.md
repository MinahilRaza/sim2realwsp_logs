HYPOTHESIS: unknown

The data loaded fine; no prior notes exist. Now I compare the 20 target episodes with their matched training episodes (seeds 0–19): first observations (should be identical if the initial state is the same), the phase first-steps, the returns, and the first step at which observations or actions diverge. If step-0 observations match exactly, the environment change is in the dynamics and I will look at how the state evolves for identical actions in the first few steps (joint tracking, pot motion), which should pinpoint which physical quantity changed.

```python
to = tg['obs']; ta = tg['actions']; tro = tr['obs'][:20]; tra = tr['actions'][:20]
print("seeds match:", np.all(tr['seed'][:20]==tg['seed']))
d0 = np.abs(to[:,0]-tro[:,0]).max(axis=0)
print("max |obs0 diff| per field:")
for k,s in OBS_FIELDS.items():
    print(f"  {k:22s} {d0[s].max():.2e}")
# phase first steps
pn = list(tr['phase_names'])
print("\nep seed  trSucc tgSucc  trRet  tgRet |", pn)
for i in range(20):
    print(i, tr['seed'][i], tr['success'][i], tg['success'][i], f"{tr['episode_return'][i]:.0f} {tg['episode_return'][i]:.0f} |", tr['phase_first_step'][i], tg['phase_first_step'][i])
# first divergence step of obs & actions
for i in range(20):
    do = np.abs(to[i]-tro[i]).max(axis=1); da = np.abs(ta[i]-tra[i]).max(axis=1)
    fo = np.argmax(do>1e-6) if (do>1e-6).any() else -1
    fa = np.argmax(da>1e-6) if (da>1e-6).any() else -1
    print(i, "first obs div step", fo, "first act div step", fa, "obsdiff@1", f"{do[1]:.2e}", "@2", f"{do[2]:.2e}", "@5", f"{do[5]:.2e}")
```