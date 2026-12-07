HYPOTHESIS: In the target, the pot's position observation (pot_pos, and with it handle0/1_xpos and gripper_to_handle0/1) is corrupted by a bias of about +1 cm in x plus about 3 mm of per-step noise. The pot itself sits still, so the arms are guided to the wrong place and grasps fail or slip.

Run 3 shows that at rest the training pot_pos is constant, while the target pot_pos jitters by several mm every step around a value shifted by about +1 cm in x. The same offset appears on all four pot-derived position fields at each step, and the quaternion and joint values are untouched. So it looks like one perturbation applied to the observed pot position, not a moved pot. Next I will measure it during the rest phase (steps 0-10, before any contact): the per-axis mean and std of target minus train, whether the bias is constant across episodes or varies per episode, and whether the quaternion is also noisy later. A constant mean across episodes with small within-episode std would confirm a fixed sensor bias plus white noise. A mean that varies by episode would point to a per-episode random offset, which needs a different fix.

```python
rows=[]
for i, s in enumerate(seeds_tg):
    true0 = tr['obs'][s, 0, 0:3]
    d = tg['obs'][i, :12, 0:3] - true0   # pot not yet touched (first reach ~13+)
    # check other pot fields equal same offset
    dh1 = tg['obs'][i, :12, 10:13] - tr['obs'][s,0,10:13]
    dg1 = tg['obs'][i, :12, 16:19] - (tr['obs'][s,0,10:13] - tg['obs'][i,:12,104:107])
    rows.append(dict(seed=s, mx=d[:,0].mean(), my=d[:,1].mean(), mz=d[:,2].mean(), sx=d[:,0].std(), sy=d[:,1].std(), sz=d[:,2].std(),
                     h1consist=np.abs(dh1-d).max(), g1consist=np.abs(dg1-d).max()))
df=pd.DataFrame(rows); print(df.round(4).to_string())
print('mean of means', df[['mx','my','mz']].mean().round(4).values, 'std of means', df[['mx','my','mz']].std().round(4).values)
print('mean within std', df[['sx','sy','sz']].mean().round(4).values)
# quaternion noise over time
q = tg['obs'][:, :12, 3:7]; print('quat std over first 12 steps (target)', np.round(q.std(1).mean(0),5), ' train', np.round(tr['obs'][seeds_tg,:12,3:7].std(1).mean(0),5))
```