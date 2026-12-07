HYPOTHESIS: the target environment changes the cube itself (its initial pose/size differs from the matched training episode by up to 1.6 cm, and lifted cubes rise higher but are later dropped), so the policy's grasp is less reliable.

The matched initial observations differ only in cube_pos / gripper_to_cube_pos (x up to 1.6 cm, y 0.9 cm, z 0.8 cm), everything else identical — so despite "same initial state", the cube in the target starts at a different position/height. Target cubes also reach higher max z (0.875 vs 0.866) and in the failures fall back to the table late in the episode (ep 0, 10, 11 final z ≈ 0.819). I will now inspect the initial cube pose per episode (z gives the half-size since the cube rests on the table), the cube quaternion, and the time series of cube z, gripper opening (gripper_qpos) and the gripper action in failing episodes to see when and how the cube is lost.

```python
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("ep | train cube0 xyz | target cube0 xyz | dz | train quat | target quat")
for e in range(20):
    print(e, obs_tr[e,0,0:3], obs_tg[e,0,0:3], round(obs_tg[e,0,2]-obs_tr[e,0,2],4), obs_tr[e,0,3:7], obs_tg[e,0,3:7])
print('train all 100 initial cube z:', np.unique(np.round(obs_tr[:,0,2],4)))
print('target initial cube z:', np.unique(np.round(obs_tg[:,0,2],4)))
```