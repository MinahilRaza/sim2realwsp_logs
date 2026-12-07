HYPOTHESIS: the cube is about three times heavier in the target environment; its larger table friction slows the finger that pushes it, so it is clamped off-centre and the policy reads that as a sideways reach error and presses the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy on an out-of-range tilt reading.

The combined edit passes the stated acceptance check. The stall is predicted to settle at 47.7 mm with the heavy cube (no stable lift originally, 37.7 mm with the feed-forward alone). Normal holds move by +2.3 mm in the target and +1.0 mm in training. Nothing changes before contact (arm change 0.006–0.012 up to step 86). The episodes with the largest post-contact changes are exactly the troubled ones: 15, 16, 18 and 6 in the target, and the frozen or failed episodes 84, 37, 57, 65, 89, 86 and 22 in training.

One loose end could raise the value of the feed-forward. The target holds droop by far more than the 2 mm the stiff height loop allows (the gripper falls 9 mm in episode 1), yet the policy's instantaneous set-point always matched the current height. That pattern would arise if the load slowly pushes the arm along joint directions the policy regulates only weakly, so the set-point itself wanders. If so, a feed-forward that cancels the load on all three joints removes the push in every direction, not only the vertical one. I will test this by comparing, in matched holds, how the joints and the gripper position drift between step 150 and the end in each environment, and whether the extra target drift lies along the measured load direction. I will also make the tilt edit exactly neutral for an upright cube by folding the removed columns' constant into the bias.

```python
ok = [i for i in range(20) if Ts[i, 150:].all() and Gs[i, 150:].all()]
print('matched pairs held from t=150 in both environments:', ok)
dq_tr = To[ok, 499, 10:17] - To[ok, 150, 10:17]; dq_tg = Go[ok, 499, 10:17] - Go[ok, 150, 10:17]
de_tr = (To[ok, 499, 45:48] - To[ok, 150, 45:48]) * 1000; de_tg = (Go[ok, 499, 45:48] - Go[ok, 150, 45:48]) * 1000
dc_tr = (To[ok, 499, 7:10] - To[ok, 150, 7:10]) * 1000; dc_tg = (Go[ok, 499, 7:10] - Go[ok, 150, 7:10]) * 1000
print('joint drift t=150->499 (mrad), mean over pairs: train ', (dq_tr.mean(0) * 1000).round(1))
print('                                               target', (dq_tg.mean(0) * 1000).round(1))
print('                                   target - train    ', ((dq_tg - dq_tr).mean(0) * 1000).round(1), ' (sd across pairs', ((dq_tg - dq_tr).std(0) * 1000).round(1), ')')
print('gripper position drift (mm) x,y,z: train', de_tr.mean(0).round(1), ' target', de_tg.mean(0).round(1), ' difference', (de_tg - de_tr).mean(0).round(1), ' sd', (de_tg - de_tr).std(0).round(1))
print('in-hand cube drift (g2c, mm) x,y,z: train', dc_tr.mean(0).round(1), ' target', dc_tg.mean(0).round(1))
load_dir = np.array([0, 0.126, 0, -0.065, 0, -0.056, 0]); load_dir /= np.linalg.norm(load_dir)
dd = (dq_tg - dq_tr)
print('extra target joint drift projected on the load direction (mrad): mean %.1f, per pair:' % (dd @ load_dir).mean() * 1 if False else '', ((dd @ load_dir) * 1000).round(1))
print('   fraction of extra drift norm along load direction:', (np.abs(dd @ load_dir) / np.linalg.norm(dd, axis=1)).round(2))
# what vertical displacement does the extra joint drift correspond to (Jacobian at hold config)?
Jh = jac_b(Go[ok, 300, 10:17])[:, :3, :]
dz_from_dq = np.einsum('nij,nj->ni', Jh, dd) * 1000
print('gripper displacement implied by the extra joint drift (mm) x,y,z:', dz_from_dq.mean(0).round(1))
# time course of the height difference target - train for held pairs
tt = [110, 130, 150, 200, 250, 300, 350, 400, 450, 499]
print('mean gripper z (mm above table) train :', ' '.join(f'{(To[ok, t, 47].mean()-0.8)*1000:6.1f}' for t in tt))
print('                               target:', ' '.join(f'{(Go[ok, t, 47].mean()-0.8)*1000:6.1f}' for t in tt))
print('mean cube z train :', ' '.join(f'{(To[ok, t, 2].mean()-0.8)*1000:6.1f}' for t in tt))
print('          target  :', ' '.join(f'{(Go[ok, t, 2].mean()-0.8)*1000:6.1f}' for t in tt))
print('mean gripper x train :', ' '.join(f'{To[ok, t, 45].mean()*1000:6.1f}' for t in tt))
print('               target:', ' '.join(f'{Go[ok, t, 45].mean()*1000:6.1f}' for t in tt))
```