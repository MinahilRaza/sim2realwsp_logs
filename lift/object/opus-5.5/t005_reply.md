HYPOTHESIS: The target cubes are larger (half-size 2.40-2.50 cm vs 2.00-2.20 cm in training; the same random draw is mapped to a new range). The policy's inputs while acting on such a cube fall outside its training range: resting cube z is ~3.5 mm higher, and finger opening while holding is ~1-3 cm wider. Probably it then misjudges grasp state (re-opens, closes early, drops).

The spawn heights give the implied half-size exactly. Target half = 0.0240-0.0250, mapping monotonically from training's 0.0200-0.0220 for the same seed. Finger separation while holding is consistently larger in the target (e.g. 0.069 vs 0.046 on ep 0). So the cube is bigger, not the table raised. Several target episodes also show slow reaching (ep 18 reach at step 275 vs 88; ep 16 at 153 vs 90; ep 6 at 134 vs 90). The policy's gripper command also turns negative while holding (ep 0 target: −0.50 at step 400). Next I will print the normalisation stats for the key inputs (cube_pos, gripper_to_cube, gripper_qpos) and look at the slow-reach and drop episodes in detail. Together these should show which shifted input the network reacts to.

```python
m=NORM['obs_mean']; v=NORM['obs_var']; s=np.sqrt(v+NORM['epsilon'])
for k in ['cube_pos','gripper_to_cube_pos','eef_pos','gripper_qpos','gripper_qvel','cube_quat']:
    sl=OBS_FIELDS[k]; print(k, 'mean',m[sl].round(4),'std',s[sl].round(4))
print('clip',NORM['clip_obs'])
# normalised shift of resting cube z and of finger seps
print('cube_z shift in sigmas', 0.0035/s[2])
print('finger qpos shift in sigmas (0.01)', 0.01/s[56:58])
for e in [18,1,10]:
    print('EP',e); steps=[60,70,80,85,90,95,100,110,120,140,160,200,250,280,300,350,400,450,499]
    print(pd.concat([ts(tr,e,steps).add_prefix('tr_'), ts(tg,e,steps).drop(columns='t').add_prefix('tg_')],axis=1).round(4).to_string())
```