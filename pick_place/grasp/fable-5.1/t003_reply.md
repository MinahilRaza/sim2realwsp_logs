HYPOTHESIS: unknown

Initial observations are identical for matched seeds, so the environment difference shows up in the dynamics (how observations evolve given actions) rather than in the initial state. I will now track, for each matched pair, the per-step divergence of actions and of each observation field over the first ~150 steps, to find the first step at which they differ and which field diverges first (if actions are identical at a step but the next observation differs, that field reveals the dynamics change).

```python
A_tr = tr['actions'][idx_tr]; A_tg = tg['actions']
O_tr = tr['obs'][idx_tr]; O_tg = tg['obs']
for e in range(20):
    da = np.abs(A_tg[e]-A_tr[e]).max(axis=1)
    do = np.abs(O_tg[e]-O_tr[e])
    first_a = np.argmax(da>1e-6) if (da>1e-6).any() else -1
    first_o = np.argmax(do.max(axis=1)>1e-6) if (do.max(axis=1)>1e-6).any() else -1
    # which fields differ at first_o
    fields = [n for n,sl in OBS_FIELDS.items() if do[first_o, sl].max()>1e-6] if first_o>=0 else []
    print(f'seed {seeds[e]:2d} first action diff step {first_a:3d}, first obs diff step {first_o:3d}, fields: {fields}')
```