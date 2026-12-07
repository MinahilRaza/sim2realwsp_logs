HYPOTHESIS: Corruption of the cube-position observation (+1 cm x bias plus about 3 mm per-step noise) makes the policy lose the cube after lifting it. The likely route is the noisy and biased gripper_to_cube_pos driving the gripper command (a[7]) or the arm away from a stable hold.

The profile shows reaching and first lift happen at nearly the same times in both environments; reach is within 2 cm at around step 80–95, and first lift is around step 100. The failures are different:
- Target episodes 0, 10 and 11 lift the cube and then lose it for good; they spend only 31%, 15% and 8% of the time lifted.
- Episode 18 drops it and only barely recovers.
- Episode 8 fails in both environments; its final z is 0.835 in the target and 0.820 in training.

So the failure mode is losing the grasp after lifting, not failing to reach. The first gripper-close command also comes earlier in the target (e.g. step 47 vs 83 in ep 2), which suggests noise is pushing a[7] across zero. Now I'll find each drop event (is_success going 1→0) in the target episodes and print the gripper command, the finger positions, the observed g2c and the arm action magnitudes around it. If a[7] turns negative (opening) just before the drop, the gripper pathway is to blame. If a[7] stays closed while the eef moves away from the cube, the arm pathway or physics is to blame.

```python
A_tg = tg['actions']; A_tr = tr['actions']
gq = OBS_FIELDS['gripper_qpos']
for e in [0,10,11,18]:
    iss = tg['is_success'][e]
    drops = np.where((iss[:-1]==1)&(iss[1:]==0))[0]
    print(f'== ep {e} drops at', drops[:10])
    t0 = drops[0]
    for t in range(max(0,t0-12), t0+4):
        print(t, 'a7=%.2f'%A_tg[e,t,7], 'arm|a|=%.2f'%np.abs(A_tg[e,t,:7]).mean(), 'a=',A_tg[e,t,:7].round(2),
              'gq=',o_tg[e,t,gq].round(4), 'g2c=',o_tg[e,t,g2c].round(3), 'cz=%.3f'%o_tg[e,t,2], 'ez=%.3f'%o_tg[e,t,47], 'iss',iss[t])
```