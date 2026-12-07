HYPOTHESIS: The target environment changes what the policy sees of the cube position (cube_pos and gripper_to_cube_pos differ at step 0 by up to 1.6 cm while every arm quantity is identical), so the policy reaches and grasps against a wrong cube location; whether this is a fixed offset, noise, or a scale error is not known yet.

The target succeeds in 16 of 20 episodes against 19 of 20 for the matched training episodes, and the failures (episodes 0, 10, 11) lift the cube and then lose it. At step 0 all arm observations match exactly, but cube_pos and gripper_to_cube_pos differ by the same amounts, which says the cube reading is altered, not the arm. I now need to characterise that alteration: is it constant per episode, the same across episodes, varying per step, or dependent on the cube position. I will also check whether the identity gripper_to_cube_pos = cube_pos − eef_pos still holds in the target, and whether the cube appears to move before the gripper touches it. A constant offset would give identical differences in every episode; per-step noise would show as jitter in a cube that should be at rest.

```python
ot, og = tr['obs'], tg['obs']

# 1. step-0 differences per episode (target - train), cube_pos
d0 = og[:, 0, 0:3] - ot[:20, 0, 0:3]
print('step-0 cube_pos diff (target - train), per episode [m]:')
print(d0)
print('mean', d0.mean(0), 'std', d0.std(0))

# 2. consistency: gripper_to_cube_pos vs cube_pos - eef_pos, both envs
def consist(o):
    r1 = o[..., 7:10] - (o[..., 0:3] - o[..., 45:48])
    r2 = o[..., 7:10] + (o[..., 0:3] - o[..., 45:48])
    return np.abs(r1).max(), np.abs(r2).max()
print('\n|g2c - (cube - eef)| max, |g2c + (cube-eef)| max: train', consist(ot), ' target', consist(og))

# 3. is the cube reading static before contact? look at first 15 steps
for i in [0, 1, 2]:
    print('\nepisode', i, 'target cube_pos first 8 steps:')
    print(og[i, :8, 0:3])
    print('train cube_pos first 3 steps:')
    print(ot[i, :3, 0:3])

# 4. per-step jitter of cube_pos during the first 20 steps (cube should be at rest)
jt = np.abs(np.diff(ot[:20, :20, 0:3], axis=1)).mean(axis=(0, 1))
jg = np.abs(np.diff(og[:, :20, 0:3], axis=1)).mean(axis=(0, 1))
print('\nmean |step-to-step change| of cube_pos in steps 0-19: train', jt, ' target', jg)
print('std over steps 0-19 of cube_pos, mean over episodes: train', ot[:20, :20, 0:3].std(axis=1).mean(0),
      ' target', og[:, :20, 0:3].std(axis=1).mean(0))

# 5. cube z at rest and cube quat
print('\ncube z at step 0: train[0:20]', ot[:20, 0, 2])
print('cube z at step 0: target     ', og[:, 0, 2])
print('all train cube z step0: min %.4f max %.4f' % (ot[:, 0, 2].min(), ot[:, 0, 2].max()))
```