HYPOTHESIS: unknown

Most target episodes track their training twins almost exactly (identical first-lift step and nearly identical return), but episodes 0, 6, 8, 15, 16 and 18 diverge, either with lower lifted fraction or never lifting. So the environment change is not global. It either only matters in some situations (for example cube size, grasp pose or some event) or it happens at a specific time. Next I'll find the step where each matched pair diverges, and which observation channels diverge first.

```python
# divergence step per episode
for e in range(20):
    d = np.abs(O_tr[e]-O_tg[e]).max(axis=1)
    idx = np.where(d>1e-3)[0]
    first = idx[0] if len(idx) else -1
    # which fields diverge first
    if first>=0:
        dd = {k: np.abs(O_tr[e,first,s]-O_tg[e,first,s]).max() for k,s in OBS_FIELDS.items()}
        top = sorted(dd.items(), key=lambda kv:-kv[1])[:3]
        top = [(k, round(float(v),4)) for k,v in top]
    else: top=None
    # action divergence
    da = np.abs(A_tr[e]-A_tg[e]).max(axis=1)
    ia = np.where(da>1e-3)[0]
    print(e, 'succ tr/tg', int(tr['success'][e]), int(tg['success'][e]), 'first obs div', first, 'first act div', ia[0] if len(ia) else -1, top)
```