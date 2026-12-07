HYPOTHESIS: The target environment seems to report a different cube position from step 0 (cube_pos and gripper_to_cube_pos differ by up to 1.6 cm while all arm observations match exactly), possibly a cube-position observation offset or a changed cube placement.

The first run showed target success 16/20 (0.80) against 0.91 in training; the matched first 20 training episodes succeeded 19/20. At step 0 every arm-related observation is identical between matched episodes. Only cube_pos (0-2) and gripper_to_cube_pos (7-9) differ, by up to 1.6 cm in x, 0.9 cm in y and 0.8 cm in z. Next I'll print the per-episode step-0 differences in cube_pos to see whether they are a constant offset (sensor bias or a shifted frame), a scaling, or random. I'll also check whether gripper_to_cube_pos stays consistent with cube_pos - eef_pos, i.e. whether the observation is internally consistent. A constant offset across episodes would support a sensor-offset or shifted-placement explanation; random differences would point to a different placement distribution.

```python
o_tr = tr['obs'][:20]; o_tg = tg['obs']
cp = OBS_FIELDS['cube_pos']; g2c = OBS_FIELDS['gripper_to_cube_pos']; eef = OBS_FIELDS['eef_pos']
diff0 = o_tg[:,0,cp]-o_tr[:,0,cp]
print('cube_pos target-train at t0 per episode:\n', np.c_[np.arange(20), o_tr[:,0,cp], o_tg[:,0,cp], diff0])
# consistency: g2c vs cube - eef
for name,o in [('train',o_tr),('target',o_tg)]:
    c = o[:,:,g2c] - (o[:,:,cp]-o[:,:,eef])
    c2 = o[:,:,g2c] - (o[:,:,eef]-o[:,:,cp])
    print(name, 'g2c-(cube-eef) max', np.abs(c).max(), ' g2c-(eef-cube) max', np.abs(c2).max())
# cube z at t0 vs cube size? table at 0.8
print('cube z t0 train', o_tr[:,0,2]-0.8, '\ntarget', o_tg[:,0,2]-0.8)
print('quat t0 train', o_tr[:3,0,3:7], '\ntarget', o_tg[:3,0,3:7])
```