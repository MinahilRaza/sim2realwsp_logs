HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm world-frame bias plus σ≈3 mm white noise to the carton-position observation; the policy reads the carton mainly through the gripper-frame milk_to_eef_pos, so it steers the hand ~2 cm off the true carton and the grasp fails or is delayed.

A constant correction of the relative field leaves errors of mean (5, 3, 2) mm, max 3 cm, whereas a quaternion-linear correction (first-order expansion of R(q)^T b around the typical gripper orientation) leaves only (0.6, 1.4, 0.9) mm on average, and quaternion signs are consistent (x > 0 always), so the linear form is well-posed. Before editing, I verify the failure mechanism directly in the target data: for each target episode, at the first gripper-close command, compare the hand position with the true carton position (observed minus the bias) and with the training episode of the same seed, and look at what happens in the episodes that never grasp (e.g. seed 20, seed 8). If failures show the hand consistently displaced by ≈(+1.5, +1.5) cm from where it is in training at closure, the mechanism is confirmed.

```python
Otg = tg['obs']; Atg = tg['actions']
def first_close(A):
    t = np.where(A[:,7]>0)[0]; return t[0] if len(t) else -1
print('seed lab | tr: t_close, eef-true_milk (world) | tg: t_close, eef-true_milk (obs-b) | tg grasp_first')
for i,s in enumerate(idx):
    tt = first_close(Ar[s]); tgc = first_close(Atg[i])
    dtr = O[s,tt,49:52]-O[s,tt,7:10] if tt>=0 else None
    dtg = Otg[i,tgc,49:52]-(Otg[i,tgc,7:10]-b) if tgc>=0 else None
    print(s, lab_tg.label[i][:4], '| tr', tt, np.round(dtr,3), '| tg', tgc, np.round(dtg,3), '| grasp', tg['phase_first_step'][i,1], 'reach', tg['phase_first_step'][i,0])
# seed 20: what does the hand do?
i20 = idx.index(20)
print('seed20 target eef_pos every 50 steps:\n', Otg[i20,::50,49:52])
print('seed20 target milk_pos(obs) every 50 steps:\n', Otg[i20,::50,7:10])
print('seed20 target gripper action every 25:', np.round(Atg[i20,::25,7],2))
print('seed20 train gripper action every 25:', np.round(Ar[20,::25,7],2))
```