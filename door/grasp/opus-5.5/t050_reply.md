HYPOTHESIS: The weaker target gripper produces finger readings the policy misinterprets. During approach, finger 1 is pinned by the lever while finger 2 reads "open", so the sideways push continues and the jam persists. During hold, finger 1 is levered fully open and finger 2 reads "closed", so the pull drops.

The alpha comparison shows a clear trade-off. Alpha = 1 (read the handle-side finger) gives the strongest jam relief: ep7's lateral push goes from +36 to -26, ep16 to +10, and ep5 only to +21. Its side effects in training pull/hold are about +8-19% effort, plus more "close" gripper commands (pull a7 > 0: 63% → 88%). Alpha = 0.5 (true half-aperture) halves those side effects and matches the training hold effort in the target better (44.9 vs training 39.2, compared with 53.8 for alpha = 1). However, it barely relieves ep5 (+33) and ep16 (+25). ep5 is the case that decides between them, because its lateral push stays positive even under A1. To see whether that is a reading problem or a property of the state, I will sweep the finger-2 input value on recorded ep5 and ep14 jam states (an input counterfactual, original weights). I will compare the result with the same sweep on training opening states at similar handle positions. If the ep5 push only reaches ≤ 0 when q2 reads nearly closed (> -0.01), then even a perfect finger-1 reading (-0.020) cannot fully stop the push. In that case the remaining relief has to come from how strongly the policy reacts to the blocked finger, not from what it reads.

```python
def lat_push_with_q2(Ob_states, q2val, Wd=Wor):
    X = Ob_states.copy(); X[:, 61] = q2val
    return cmd_local_batch(X, act(X, Wd))
q2grid = [-0.040, -0.030, -0.020, -0.010, -0.005, 0.0]
sets = {'tg ep5 jam t50-250': Otg[5, 50:250], 'tg ep14 t54-110': Otg[14, 54:110], 'tg ep7 jam t40-86': Otg[7, 40:86],
        'tg ep16 jam t39-49': Otg[16, 39:49]}
# training opening states with handle still beside finger1 (loc y>0.025) and d<5cm, phase 0
tr_open = []
for e in range(100):
    for t in range(30, 120):
        l,_ = to_local(Otr, e, t)
        if ph_tr[e,t]==0 and l[1] > 0.025 and np.linalg.norm(Otr[e,t,h2e]) < 0.05: tr_open.append(Otr[e,t])
sets['tr opening, lever beside f1'] = np.array(tr_open)
print('n train opening states:', len(tr_open))
for nm_, St_ in sets.items():
    row = []
    for qv in q2grid:
        c = lat_push_with_q2(St_, qv); row.append(f'{c[:,1].mean():+5.0f}/{c[:,2].mean():+4.0f}')
    print(f'{nm_:30s} q1 mean {1000*St_[:,60].mean():4.1f}mm | lat/z push for q2=', ' '.join(f'{q:+.3f}:{r}' for q, r in zip(q2grid, row)))
```