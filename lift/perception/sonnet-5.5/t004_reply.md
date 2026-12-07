HYPOTHESIS: the target environment shifts the cube position that the policy sees (about +1 cm in x), and that, together with possibly different holding dynamics, causes the failures.

At step 0 the only differing fields are cube_pos and gripper_to_cube_pos. Both are shifted by about +1 cm in x, with a per-episode spread of about 3 mm. Everything else matches exactly. This is either a real placement difference or an observation bias. I'll test whether gripper_to_cube_pos equals cube_pos − eef_pos in both datasets, whether the shift persists over time, and how it behaves after the cube has been grasped. A real physical shift should stay consistent with the eef/cube geometry, while a pure sensor offset would not.

```python
# consistency check: g2c == cube - eef ?
for nm, O in [('train',O_tr),('target',O_tg)]:
    r = O[:,:,7:10] - (O[:,:,0:3]-O[:,:,45:48])
    print(nm, 'g2c - (cube-eef): mean', r.reshape(-1,3).mean(0), 'std', r.reshape(-1,3).std(0), 'max', np.abs(r).max())
# cube z at step 0 and table
print('cube z step0 train', O_tr[:,0,2].mean(), 'target', O_tg[:,0,2].mean())
# diffs over time for matched episodes, before any divergence: first 5 steps
for t in [0,1,2,5,10,20]:
    dd = O_tg[:,t]-O_tr[:20,t]
    print(t, 'cube diff mean', dd[:,0:3].mean(0), 'eef diff mean', dd[:,45:48].mean(0), 'g2c', dd[:,7:10].mean(0))
# cube xy at step0: train vs target
print('train cube xy range', O_tr[:,0,0:2].min(0), O_tr[:,0,0:2].max(0))
print('target cube xy range', O_tg[:,0,0:2].min(0), O_tg[:,0,0:2].max(0))
print('eef pos step0', O_tr[0,0,45:48])
```