HYPOTHESIS: The offline check passes. With k from 0.35 to 0.8, the predicted last-step cube z exceeds 0.84 in all 19 non-stall target episodes, including the originally failing 10 and 15 (0.842–0.849 predicted against 0.837 now). The fraction of last-100 steps above the threshold rises from 0.869 to 0.98–0.996. The weak spots are the wide-grip episodes (1, 10, 15), where the gate dips and the effective add is 3.4–4.3 mm/step instead of the usual 4.8. At k = 0.8 episodes 10 and 15 have only about 2 mm of margin.

The loss is asymmetric. Over-lifting costs nothing for success, while a shortfall in a wide-grip episode costs the episode. So a modest increase of the feed-forward margin from 1.5× to 1.75× the physical weight difference is justified, because it compensates the gate dip in these episodes. First I check that the resulting higher hold stays inside the policy's training distribution. I compare the train hold eef z and cube z distribution with the predicted new target hold, using Δw/k, and look at the upper tail, since states far above the training range would be off-distribution.

```python
ez_hold_tr = Otr[...,47][mtr]; z_hold_tr=Otr[...,2][mtr]
print('train hold eef z percentiles 1/5/50/95/99/max:', np.round(np.percentile(ez_hold_tr,[1,5,50,95,99,100]),4))
print('train hold cube z percentiles 1/5/50/95/99/max:', np.round(np.percentile(z_hold_tr,[1,5,50,95,99,100]),4))
# predicted new hold (eef z) for target and train at 1.5x vs 1.75x
for nm,O,m,Jm in (('target',Otg,mtg,Jtg),('train',Otr,mtr,Jtr)):
    add=dCz_all = 0.05*np.einsum('etj,etj->et',Jm[...,2,:],(acts(Wc,O)-acts(Wo,O))[...,:7])*1000
    a15=add[m].mean(); a175=a15*7/6
    ez=O[...,47][m].mean()
    for k in (0.52,0.8):
        print(f'{nm}: eef z hold now {ez:.4f}; predicted at 1.5x (k={k}) {ez+a15/k/1000:.4f}; at 1.75x {ez+a175/k/1000:.4f}')
# how much of train hold time is above a given eef z
for thr in (0.870,0.875,0.880):
    print(f'train hold frac steps eef z > {thr}: {(ez_hold_tr>thr).mean():.3f}')
# does unit-125 gate or any policy output saturate at higher z? check joint-1 action in hold (largest component) vs clip
Ae_hold=acts(Wc,Otg)[mtg]
print('target hold edited action |a|>0.95 fraction per joint:', np.round((np.abs(Ae_hold[:,:7])>0.95).mean(0),3))
```