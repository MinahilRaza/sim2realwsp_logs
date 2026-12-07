HYPOTHESIS: unknown (initial carton position differs by ~2 cm in xy and ~0.8 cm in z between matched seeds, suggesting a changed object geometry or placement)

The matched-seed comparison shows: in the target, grasp onset is delayed a lot (e.g. seed 15: 194 vs 63; seed 18: 280 vs 82; seed 31: 366 vs 59), lift often never happens, and the carton's initial position differs by up to 2 cm horizontally and 0.8 cm vertically despite the same seed. The arm starts identically. A z offset of the carton centre at rest means a different carton size (or it rests differently), which would change where the policy must grasp. I'll now print the actual step-0 carton positions and quaternions for matched seeds, and the carton's resting z over the first 50 steps, to determine whether the carton is taller/shorter, shifted, or tilted.

```python
np.set_printoptions(precision=4, suppress=True, linewidth=200)
print('seed | milk_pos tr step0 | milk_pos tg step0 | diff')
for i,s in enumerate(idx):
    print(s, o_tr[i,0,7:10], o_tg[i,0,7:10], o_tg[i,0,7:10]-o_tr[i,0,7:10])
print('milk_quat tr/tg step0 for a few')
for i in range(5): print(o_tr[i,0,10:14], o_tg[i,0,10:14])
print('milk_to_eef_pos step0 tr/tg', o_tr[0,0,0:3], o_tg[0,0,0:3])
print('eef_pos step0', o_tr[0,0,49:52], o_tg[0,0,49:52])
# resting z over first 40 steps
print('milk z first 40 steps tr seed0:', o_tr[0,:40:5,9])
print('milk z first 40 steps tg seed0:', o_tg[0,:40:5,9])
# mean carton z at step 0 across all 100 train
print('train step0 z mean/std', tr['obs'][:,0,9].mean(), tr['obs'][:,0,9].std())
print('target step0 z mean/std', tg['obs'][:,0,9].mean(), tg['obs'][:,0,9].std())
```