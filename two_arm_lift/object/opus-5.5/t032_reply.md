HYPOTHESIS: The target pot's body is larger (rim/handles +2.8 cm higher, handles 1.4 cm further out; mass ~unchanged). The policy's feedforward approach brings the open fingertips down onto the taller rim/handle loop before the gripper is over its grasp corner, and the arm jams there. The lift also stops at about the training absolute handle height, leaving the bottom marginal.

The model screen shows the approach height profile is very robust to every perception change and to scaling the shoulder rows. Robot0's target rim clearance stays at 1.3–2.4 cm against 4.4–4.6 cm for training starts, because the descent is a feedforward, saturated program. Before building a stronger intervention, I need to confirm the rim-clearance mechanism causally within the training data. If training episodes that happen to pass low over the rim zone (10th percentile 2.2 cm) also grasp late or fail, low rim clearance really causes jams. If they grasp normally, the target failure lies elsewhere, for example in where the fingertips land relative to the bars or in the closing decision. So I'll relate each training episode's per-robot rim clearance to its grasp onset and success, and list the target episodes for comparison.

```python
mh_tr0,_ = rim_crossing_stats(Otr, 0, 60); mh_tr1,_ = rim_crossing_stats(Otr, 1, 60)
pfs = tr['phase_first_step']
for r, mh in [(0, mh_tr0), (1, mh_tr1)]:
    g = pfs[:, 2+r]
    fin = np.isfinite(mh)
    bins = [(-9, 2.5), (2.5, 3.5), (3.5, 5), (5, 99)]
    print(f'robot{r} training: rim clearance bins -> n, median first grasp step, frac grasp after 100 or never, success')
    for lo_,hi_ in bins:
        m = fin & (mh>=lo_) & (mh<hi_)
        if m.sum()==0: continue
        gg = g[m]; late = ((gg<0)|(gg>100)).mean()
        print('   ', (lo_,hi_), m.sum(), np.median(np.where(gg<0, 999, gg)), late.round(2), tr['success'][m].mean().round(2))
    m = ~fin; gg=g[m]
    print('    never in rim zone', m.sum(), np.median(np.where(gg<0,999,gg)), ((gg<0)|(gg>100)).mean().round(2), tr['success'][m].mean().round(2))
```