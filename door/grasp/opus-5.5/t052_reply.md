HYPOTHESIS: The weaker target fingers cannot resist the policy's full sideways push. Recorded target data show finger 1 stalls whenever the lateral push exceeds about +30 mm with z below -5, which is the push the policy gives when finger 2 reads "fully open". In training the same pushes are resisted.

The descriptive model is clear-cut. With the lever beside a still-opening finger 1, target finger 1 opens at only 0.08 mm/step in the 342 states with lateral push above +30, versus 0.95-1.23 mm/step at +10..+30 and 2.2 mm/step at ≤ 0. Training opens at 1.05-1.32 mm/step in every bin. This gives a data-based criterion. A1 moves ep5's jam push (+21/-1), ep16's (+10/+2) and ep7's (-26/+19) out of the stall regime. Alpha = 0.5 leaves ep5 at +33/-8, inside it. The remaining risk is closed-loop. As finger 1 opens under A1, its reading rises and the push climbs back toward +30 near q1 ≈ 0.03, which may recreate an ep14-like shallow stall. I will therefore count, per target episode, how many of these opening states sit in the stall regime (lat > 30) under the recorded actions, A1 and alpha = 0.5, split by finger-1 opening (<25 mm vs 25-34 mm). The second split is the shallow-jam band. If A1 empties the deep band but not the shallow band, I need an additional component that covers finger 1 at about 25-34 mm.

```python
def stall_counts(df_, Ob):
    St_ = np.array([Ob[e,t] for e,t in zip(df_.ep, df_.t)])
    out = {'rec': df_.lat.values}
    for nm_, Wd_ in [('A1', W_A1), ('a0.5', W_a[0.5])]:
        out[nm_] = cmd_local_batch(St_, act(St_, Wd_))[:, 1]
    out['orig_cf'] = cmd_local_batch(St_, act(St_, Wor))[:, 1]
    return out
sc_ = stall_counts(d_tg, Otg)
d_tg2 = d_tg.copy()
for k_, v_ in sc_.items(): d_tg2['s_'+k_] = v_ > 30
d_tg2['band'] = np.where(d_tg2.q1 < 25, 'deep<25', 'shallow25-34')
print('consistency recorded vs recomputed orig lat (max abs diff):', np.abs(sc_['rec']-sc_['orig_cf']).max().round(3))
print(d_tg2.groupby('band')[['s_orig_cf','s_A1','s_a0.5']].agg(['sum','count']).to_string())
print(d_tg2.groupby('ep')[['s_orig_cf','s_A1','s_a0.5']].sum().T.to_string())
sc_tr = stall_counts(d_tr, Otr)
print('TRAIN opening states lat>30: orig %d, A1 %d, a0.5 %d of %d' % ((sc_tr['orig_cf']>30).sum(), (sc_tr['A1']>30).sum(), (sc_tr['a0.5']>30).sum(), len(d_tr)))
```