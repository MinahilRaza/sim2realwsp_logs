HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm world-frame bias plus σ≈3 mm white noise to the carton-position observation; the policy, which reads the carton mainly through the gripper-frame milk_to_eef_pos, closes the gripper when the *biased* reading matches its learned grasp pattern, so the true carton is ~2 cm off (mostly along the gripper's y axis, the finger-opening direction) and the fingers knock or miss it.

The first-close test was uninformative because the gripper command chatters early in every episode, so I'll instead compare the true carton offset in the gripper frame at the actual grasp onset: in training (where the reading is true) versus in the target (reading minus R^T b). If the target grasps happen with the true carton displaced by about −R^T b ≈ (−0.3, +1.9, −0.5) cm relative to the training pattern, and if in target failures the carton gets displaced/knocked (true carton moves before any grasp), the mechanism is confirmed. I'll also check how far the true carton moves before grasp in target vs training episodes.

```python
def rel_true_at(Oep, t, biased):
    Rm = R.from_quat(Oep[t,52:56]).as_matrix()
    p = Oep[t,7:10] - (b if biased else 0)
    return Rm.T@(p-Oep[t,49:52])
print('gripper-frame TRUE carton offset at grasp onset')
tr_rel=[]; 
for s in range(100):
    g = tr['phase_first_step'][s,1]
    if g>0: tr_rel.append(rel_true_at(O[s],g,False))
tr_rel=np.array(tr_rel); print('train mean', tr_rel.mean(0), 'std', tr_rel.std(0))
tg_rel=[]
for i,s in enumerate(idx):
    g = tg['phase_first_step'][i,1]
    if g>0: tg_rel.append(rel_true_at(Otg[i],g,True))
tg_rel=np.array(tg_rel); print('target mean', tg_rel.mean(0), 'std', tg_rel.std(0))
print('expected shift -R^T b ~', -G_tr[mask_pre].mean(0))
# carton displacement before grasp (true pos drift from rest): compare milk xy at step 30 vs at grasp onset-1 (or step 499)
print('seed lab | carton xy displacement before grasp (train, target[obs, noise ~3mm])')
for i,s in enumerate(idx):
    gtr = tr['phase_first_step'][s,1]; gtg = tg['phase_first_step'][i,1]
    e_tr = gtr-1 if gtr>0 else 499; e_tg = gtg-1 if gtg>0 else 499
    dtr = np.linalg.norm(O[s,e_tr,7:9]-O[s,30,7:9]); dtg = np.linalg.norm(Otg[i,e_tg-5:e_tg].mean(0)[7:9]-Otg[i,25:35].mean(0)[7:9])
    print(s, lab_tg.label[i][:4], f'{dtr:.3f}', f'{dtg:.3f}', ' z at end-of-approach tr/tg', f'{O[s,e_tr,9]:.3f}', f'{Otg[i,e_tg-5:e_tg,9].mean():.3f}')
```