HYPOTHESIS: The target environment shifts the pot's observed or actual position by about 1 cm: at step 0 only the pot-related position fields differ, all by the same ~1 cm. This could be a constant offset, noise, or a different placement; not yet resolved.

Matched episodes already differ at step 0. The difference is confined to pot_pos, handle0/1_xpos and gripper_to_handle0/1, all by the same magnitude (0.8-1.6 cm), while joint positions are identical. So either the pot sits somewhere else, or its position observation carries an offset or noise. Next I will print the step-0 difference vector (x, y, z) for every matched episode, and check whether it is constant, random from step to step, or tied to pot rotation. I will also check whether the pot's z at rest is different, which would suggest a different pot size or table height. A constant vector across episodes would mean a systematic offset (sensor bias or geometry). A vector that changes over time while the pot is at rest would mean observation noise.

```python
idx_tr = seeds_tg  # train ep index == seed
for i, s in enumerate(seeds_tg):
    o_t = tg['obs'][i]; o_r = tr['obs'][s]
    dp = o_t[0, 0:3] - o_r[0, 0:3]
    dh0 = o_t[0, 7:10] - o_r[0, 7:10]
    dq = o_t[0, 3:7] - o_r[0, 3:7]
    dg0 = o_t[0, 13:16] - o_r[0, 13:16]
    print(s, 'dpot', np.round(dp,4), 'dh0', np.round(dh0,4), 'dg0', np.round(dg0,4), 'dquat', np.round(dq,4), 'potz_t', round(float(o_t[0,2]),4), 'potz_r', round(float(o_r[0,2]),4))
# Is pot at rest in first 10 steps? variability of pot_pos over time in target vs train
i=0; s=seeds_tg[0]
print('target pot_pos t0-10\n', np.round(tg['obs'][i, :12, 0:3],4))
print('train  pot_pos t0-10\n', np.round(tr['obs'][s, :12, 0:3],4))
```