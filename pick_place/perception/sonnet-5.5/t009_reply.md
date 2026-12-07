HYPOTHESIS: Unchanged. The target reports the carton at true + b (b = (+1.49, +1.50, 0) cm, world frame) + about 3 mm white noise, in both milk_pos and milk_to_eef_pos. The policy grasps about 2.1 cm off the real carton.

At step 0 the model is exact (error 0.0): target milk_to_eef_pos = R0^T (observed milk_pos − true milk_pos), with R0 from the current eef_quat. So the gripper-frame field carries exactly the same world-frame perturbation, rotated by the current gripper orientation. My reconstruction of the clean milk_to_eef_pos at later steps is off by about 5 mm even in training data, though. So my guess at robosuite's exact lag or frame convention is wrong, which prevents attributing the per-step rotation (previous vs current) cleanly. I'll test a few candidate formulas on the training data: no lag, previous-step lag, eef_quat vs eef_quat_site, and the current quaternion with the previous position. Then I'll use the one that reproduces training observations exactly to verify the target perturbation model at later steps.

```python
def m2e(milk, eef, q):
    return Rot.from_quat(q).inv().apply(milk-eef)
O = o_tr
cands = {
 'lag1 eef_quat': lambda e,t: m2e(O[e,t-1,F['milk_pos']], O[e,t-1,F['eef_pos']], O[e,t-1,F['eef_quat']]),
 'lag1 quat_site': lambda e,t: m2e(O[e,t-1,F['milk_pos']], O[e,t-1,F['eef_pos']], O[e,t-1,F['eef_quat_site']]),
 'lag0 eef_quat': lambda e,t: m2e(O[e,t,F['milk_pos']], O[e,t,F['eef_pos']], O[e,t,F['eef_quat']]),
 'pos lag1 quat lag0': lambda e,t: m2e(O[e,t-1,F['milk_pos']], O[e,t-1,F['eef_pos']], O[e,t,F['eef_quat']]),
 'milk lag1 eef lag0': lambda e,t: m2e(O[e,t-1,F['milk_pos']], O[e,t,F['eef_pos']], O[e,t,F['eef_quat']]),
 'milk lag0 eef lag1': lambda e,t: m2e(O[e,t,F['milk_pos']], O[e,t-1,F['eef_pos']], O[e,t-1,F['eef_quat']]),
 'lag2 eef_quat': lambda e,t: m2e(O[e,t-2,F['milk_pos']], O[e,t-2,F['eef_pos']], O[e,t-2,F['eef_quat']]) if t>=2 else np.zeros(3),
}
for name,f in cands.items():
    errs=[np.abs(f(e,t)-O[e,t,0:3]).max() for e in range(20) for t in range(2,60)]
    print(name, 'median', np.median(errs).round(6), 'max', np.max(errs).round(5))
print('eef_quat vs site diff', np.abs(O[:,:,F['eef_quat']]-O[:,:,F['eef_quat_site']]).max())
```