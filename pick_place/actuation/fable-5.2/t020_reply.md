HYPOTHESIS: The target environment makes the arm about 0.71x as fast and delays every action by two control steps; the policy's outputs depend strongly on fast signals (joint velocity, acceleration, finger velocity), so the mis-scaled arm speed biases the gripper toward closing and the dead time makes these fast feedback loops oscillate, which shows up mainly as finger flapping and badly timed closing.

The anticipation test is negative for position-type inputs, and for a clear reason: over two steps the position-type inputs change by only 0.02-0.03 normalised units, while joint velocity changes by 0.62, joint acceleration by 0.82 and finger velocity by 1.67, so advancing the arm and finger positions by one to three steps leaves the mismatch to the future reference essentially unchanged (arm 0.329 to 0.330, gripper 0.372 to 0.346, sign agreement 0.816 to 0.826). The policy's step-to-step behaviour is governed by the velocity-type inputs, and those cannot be extrapolated from a single observation. So a first-layer "advance the positions" edit would be nearly inert; what matters is how the policy reads and reacts to the fast signals. Before deciding how to treat them I need a clearer view of the gripper command over the whole approach, since my earlier "first close command" detector was triggered by near-zero dithering. I will print, per step, the training gripper command and finger opening averaged over episodes, and the target command as recorded and under the speed-corrected reading, plus the split of the command into what comes from each input group relative to a training baseline for a few target episodes.

```python
# average gripper command and finger opening per step window, aligned by time
def by_window(arr, wins):
    return [np.round(np.median(arr[:, a:b]), 3) for a, b in wins]
wins = [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 25), (25, 30), (30, 40), (40, 50), (50, 60)]
print('windows:', wins)
print('TRAIN (100 eps) median pre-clip a7     :', by_window(bt_all[:, :, 7], wins))
print('TRAIN fraction a7>0                    :', [np.round((bt_all[:, a:b, 7] > 0).mean(), 2) for a, b in wins])
print('TRAIN median finger opening            :', by_window(obs_tr[:, :, 60], wins))
print('TRAIN min-over-window finger (10th pct):', [np.round(np.percentile(obs_tr[:, a:b, 60], 10), 4) for a, b in wins])
print('TARGET median pre-clip a7 (recorded)   :', by_window(base_out[:, :, 7], wins))
print('TARGET fraction a7>0 (recorded)        :', [np.round((base_out[:, a:b, 7] > 0).mean(), 2) for a, b in wins])
print('TARGET median finger opening           :', by_window(obs_tg[:, :, 60], wins))
print('TARGET finger 10th pct                 :', [np.round(np.percentile(obs_tg[:, a:b, 60], 10), 4) for a, b in wins])
cfv = cf_variant(obs_tg, c_v=0.71)
print('TARGET cf vel/0.71: median a7          :', by_window(cfv[:, :, 7], wins))
print('TARGET cf vel/0.71: fraction a7>0      :', [np.round((cfv[:, a:b, 7] > 0).mean(), 2) for a, b in wins])
cfvo = cf_variant(obs_tg, c_v=0.71, open_grip=True)
print('TARGET cf vel/0.71 + fingers open/still: median a7 :', by_window(cfvo[:, :, 7], wins))
print('TARGET cf vel/0.71 + fingers open/still: frac a7>0 :', [np.round((cfvo[:, a:b, 7] > 0).mean(), 2) for a, b in wins])
tro = cf_variant(obs_tr, open_grip=True)
print('TRAIN cf fingers open/still: median a7 :', by_window(tro[:, :, 7], wins))
print('TRAIN cf fingers open/still: frac a7>0 :', [np.round((tro[:, a:b, 7] > 0).mean(), 2) for a, b in wins])

# detailed: train ep 0 and target ep 0, steps 0-40: finger, finger vel, a7, and a7 if fingers were open/still
print('\nstep | TRAIN ep0: finger, fvel, a7, a7(open/still) | TARGET ep0: finger, fvel, a7, a7 cf vel/.71, a7 cf vel/.71+open')
for t in range(0, 44, 2):
    print(f'{t:3d} | {obs_tr[0,t,60]:.4f} {obs_tr[0,t,62]:+.3f} {bt_all[0,t,7]:+.2f} {tro[0,t,7]:+.2f} | {obs_tg[0,t,60]:.4f} {obs_tg[0,t,62]:+.3f} {base_out[0,t,7]:+.2f} {cfv[0,t,7]:+.2f} {cfvo[0,t,7]:+.2f}')
```