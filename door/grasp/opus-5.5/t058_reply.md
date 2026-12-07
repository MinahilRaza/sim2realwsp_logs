HYPOTHESIS: The target's weaker fingers cannot withstand the policy's full lateral push (stall above about +30 mm). The policy also reads aperture from finger 2, so it neither backs off when finger 1 is pinned (deep jams) nor pulls properly with a one-sided grip (ep1 sag).

The output-strength alternative behaves as expected. C (lateral push × 0.7) alone cuts deep-band stall states only to 128/342, against 18 for A1. It does nothing for the hold (target hold effort 33.7 → 31.5) and slightly changes the turn effort. So as a single fix it is clearly inferior to A1. Combined with A1, every recorded opening state falls below the stall regime (0/342 deep, 0/99 shallow), with hold effort as for A1. That matters for a closed-loop reason. Under A1 alone, the push rises again as finger 1 reopens and would equal about +30 at a finger-1 reading of about 28 mm, so ep5 could settle into a partial-opening stall. Adding C keeps the push below about +27 even at full opening. Before relying on the +30 threshold to choose k, I will check that the stall-vs-push relation is not just an ep5 artefact. I will recompute the target opening-rate table without ep5 and, as a second check, within narrow z-push bins. If the relation (rate ≈ 0 above +30, about 1 mm/step below) holds without ep5 and within z bins, the threshold is a property of the weak finger rather than of one episode.

```python
d5 = d_tg[d_tg.ep != 5].copy()
d5['latbin'] = pd.cut(d5['lat'], [-100, 0, 10, 20, 30, 100])
print('TARGET without ep5: n=%d in %d eps' % (len(d5), d5.ep.nunique()))
print(d5.groupby('latbin', observed=True)['dq1'].agg(['count','mean','median']).round(2).to_string())
print('episodes contributing to lat>30 (no ep5):', d5[d5.lat>30].ep.value_counts().to_dict())
dd = d_tg.copy(); dd['latbin'] = pd.cut(dd['lat'], [-100, 20, 30, 100]); dd['zbin'] = pd.cut(dd['z'], [-100, -8, -3, 100])
print('TARGET dq1 mean by z-bin x lat-bin (count):')
print(dd.pivot_table(index='zbin', columns='latbin', values='dq1', aggfunc=['mean','count'], observed=True).round(2).to_string())
dr = d_tr.copy(); dr['latbin'] = pd.cut(dr['lat'], [-100, 20, 30, 100]); dr['zbin'] = pd.cut(dr['z'], [-100, -8, -3, 100])
print('TRAIN same table:'); print(dr.pivot_table(index='zbin', columns='latbin', values='dq1', aggfunc=['mean','count'], observed=True).round(2).to_string())
```