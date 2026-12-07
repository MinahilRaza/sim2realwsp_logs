HYPOTHESIS: The target cube is about 17% larger and 4.8 times heavier; three effects of modest size add up to a hover about 1 cm lower (load against the policy's finite-gain height feedback, posture following the wider finger opening, cube sitting lower in the fingers), which leaves the cube at the edge of the 0.84 m success height; in addition the policy's sideways alignment leaves the grip site up to 1.6 cm short of cubes on the +y side, a weakness that exists in training too and that the larger cube makes more frequent and harder to recover from.

The sensitivity test rules out an input-side sideways correction. During training holds the gripper-to-cube y reading stays within about 5 mm of zero, and adding 1 cm to it drops the lift command during lift-off from 0.087 to 0.019 in training and from 0.064 to below zero in the target, and shifts the predicted hold posture by 12 mm sideways and 5 mm down. So any offset on that reading that persists into closing and carrying would stall the lift and lower the hover, which is the opposite of what is needed. A sideways correction would have to act during the reach only. Before deciding whether that is worth attempting, I want to see the shape of the alignment error more exactly, because the two sides behave differently: the hand makes a fast initial move toward cubes on the -y side but not toward cubes on the +y side. I will bin the sideways offset by cube y in both environments and compare the policy's local sideways response on the two sides. If the error is one-sided, a constant shift would be the wrong correction and the question becomes whether the +y response can be strengthened inside the reach.

```python
# sideways offset just before contact vs cube_y, binned (train 100 eps + target 20)
print('offset r_y before contact vs cube_y (train):')
for lo, hi in [(-0.03, -0.02), (-0.02, -0.01), (-0.01, 0.0), (0.0, 0.01), (0.01, 0.02), (0.02, 0.03)]:
    m = (ct_tr.cube_y >= lo) & (ct_tr.cube_y < hi)
    mt = (ct_tg.cube_y >= lo) & (ct_tg.cube_y < hi)
    print('  cube_y in [%+.2f, %+.2f): train n=%2d r_y mean %+.4f (sd %.4f) ratio r/cube_y %+.2f | target n=%d r_y mean %s | train collisions %d' % (
        lo, hi, m.sum(), ct_tr.r_y[m].mean(), ct_tr.r_y[m].std(), ct_tr.r_y[m].mean() / ct_tr.cube_y[m].mean(), mt.sum(), ('%+.4f' % ct_tg.r_y[mt].mean()) if mt.sum() else 'n/a', ct_tr.coll[m].sum()))

# x direction as well
print('\noffset r_x before contact vs cube_x (train): slope %.3f intercept %.4f' % tuple(np.polyfit(ct_tr.cube_x, ct_tr.r_x, 1)))

# time course of eef_y for 3 groups, and the initial actions a0, a2
cyv = np.median(tr['obs'][:, 20:40, 1], 1)
groups = {'cube_y<-1.5cm': cyv < -0.015, '|cube_y|<0.5cm': np.abs(cyv) < 0.005, 'cube_y>+1.5cm': cyv > 0.015}
print('\ntime course (train): mean eef_y and g2c_y per group; a0, a2')
for t in [0, 1, 2, 3, 5, 8, 12, 20, 40, 60, 75]:
    s = '  t=%2d ' % t
    for gname, gm in groups.items():
        s += '| %s: eef_y %+.4f g2c_y %+.4f a0 %+.2f a2 %+.2f ' % (gname, tr['obs'][gm, t, 46].mean(), tr['obs'][gm, t, 8].mean(), tr['actions'][gm, t, 0].mean(), tr['actions'][gm, t, 2].mean())
    print(s)
print('group sizes:', {k: int(v.sum()) for k, v in groups.items()}, ' mean cube_y:', {k: round(float(cyv[v].mean()), 4) for k, v in groups.items()})

# local sideways response on each side during mid reach (t 40..70)
for gname, gm in groups.items():
    S = tr['obs'][gm][:, 40:70].reshape(-1, 60)
    ap = lat_probe(W, S, 'g2c_y', 0.005); am = lat_probe(W, S, 'g2c_y', -0.005)
    hp = lat_probe(W, S, 'hand displaced + joints', 0.005); hm = lat_probe(W, S, 'hand displaced + joints', -0.005)
    a0 = np.clip(policy_forward(W, S)[-1], -1, 1)
    print('  %-16s mid-reach: baseline c_y %+.3f | d c_y/d g2c_y %+6.1f per m | d c_y/d hand_y %+6.1f per m | implied tracking fraction of a cube displacement %.2f' % (
        gname, (a0[:, :7] @ Jy_r).mean(), (ap - am)[:, :7].mean(0) @ Jy_r / 0.01, (hp - hm)[:, :7].mean(0) @ Jy_r / 0.01,
        -((lat_probe(W, S, 'cube displaced (cube_y+g2c_y)', 0.005) - lat_probe(W, S, 'cube displaced (cube_y+g2c_y)', -0.005))[:, :7].mean(0) @ Jy_r) / ((hp - hm)[:, :7].mean(0) @ Jy_r)))
```