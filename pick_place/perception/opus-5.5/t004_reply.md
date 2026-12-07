HYPOTHESIS: The carton position observation in the target environment carries an extra offset or noise of roughly +1.4 cm in x and +1.5 cm in y, with ±0.5 cm in z. The carton itself has not moved, so the policy aims its reach and grasp at a point displaced from the real carton.

At step 0 the target milk_pos differs from training by about (+0.014, +0.015, ±0.004) m in every seed. The target milk_to_eef_pos at step 0 is not zero; it equals R^T applied to that same difference (x unchanged, y and z sign-flipped, consistent with a downward-pointing gripper frame). It looks as if an additive error is applied on top of both position fields. Next I will check, over the pre-contact steps when the carton should be stationary, whether target milk_pos is constant (a per-episode bias) or fluctuates (per-step noise). I will also check whether milk_to_eef_pos stays consistent with the lagged milk_pos and eef state, excluding step 0, and whether training milk_z is exactly 0.885. A stationary carton reading that jitters step to step would mean sensor noise; a constant shift would mean a bias.

```python
def stats_pre(o, e_lab):
    # steps before first contact: use gripper still open & eef far; just take first 40 steps
    m = o[:40,7:10]
    return m.mean(0), m.std(0)
for e in range(20):
    mt, st = stats_pre(tro[e], 0); mg, sg = stats_pre(tgo[e], 0)
    print(seeds[e], 'tr std', st, 'tg mean-tr', mg-mt, 'tg std', sg)
# step-to-step diff in target milk_pos for first 40 steps
e=0
print(np.round(tgo[e,:12,7:10]-tro[e,:12,7:10],4))
print('m2e target first steps', np.round(tgo[e,:6,0:3],4))
def consist2(o):
    R = Rot.from_quat(o[:-1,52:56])
    pred = R.inv().apply(o[:-1,7:10]-o[:-1,49:52])
    return np.abs(pred[1:]-o[2:,0:3])
c_tr = np.concatenate([consist2(tro[e]) for e in range(20)]); c_tg = np.concatenate([consist2(tgo[e]) for e in range(20)])
print('consist excl step0: train max/mean', c_tr.max(), c_tr.mean(), ' target', c_tg.max(), c_tg.mean())
```