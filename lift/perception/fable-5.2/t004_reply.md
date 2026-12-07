HYPOTHESIS: The target environment's cube sensor reads the cube position with a constant +1.0 cm bias in x and white Gaussian noise of 3 mm standard deviation on x, y and z (identical in cube_pos and gripper_to_cube_pos); the bias makes the policy grasp 1 cm off-centre and the noise makes its actions jitter, and together these let the cube slip or be released after lifting.

The pre-contact window gives a clean measurement: the reading error has mean (+10.0, −0.1, +0.2) mm and standard deviation (3.0, 2.9, 3.0) mm, the bias is the same in all 20 episodes (9.1 to 10.7 mm, consistent with a constant given the noise), it does not depend on cube position, and the noise is uncorrelated in time and close to Gaussian. cube_quat is not noisy. The arm's response slopes are slightly higher in the target, which may just reflect jittery actions, so I still need to rule out a dynamics change separately. Now I want to see how the failures actually happen: for episodes 0, 10, 11 (lifted, then lost) and 18 (lifted late), I will print the time course of cube height, finger opening, the gripper action and the apparent grip offset. I will also compare the held-phase gripper_to_cube reading between environments, because if the bias is purely in the sensor then the true grasp must sit about 1 cm off-centre in x. Seeing the gripper command flip to open while holding would implicate noise; seeing the cube slide out with the gripper still closed would implicate the off-centre grasp.

```python
ot, og = tr['obs'], tg['obs']
at, ag = tr['actions'], tg['actions']

def show(o, a, succ, i, steps):
    print('  t   cube_z  g2c_x   g2c_y   g2c_z   fing0   fing1   a7    |a_arm|max')
    for t in steps:
        print('  %3d %.4f %7.4f %7.4f %7.4f %7.4f %7.4f %5.2f  %.2f' % (
            t, o[i, t, 2], o[i, t, 7], o[i, t, 8], o[i, t, 9], o[i, t, 56], o[i, t, 57], a[i, t, 7], np.abs(a[i, t, :7]).max()))

# lifted mask from is_success; find when the cube is lost in the failing target episodes
for i in [0, 10, 11, 18]:
    s = tg['is_success'][i].astype(int)
    ch = np.flatnonzero(np.diff(s) != 0) + 1
    print('\n=== target episode %d: success=%d, lifted steps=%d, transitions at %s' % (i, tg['success'][i], s.sum(), ch[:12]))
    if len(ch) >= 2:
        t0 = ch[1]
        show(og, ag, tg['success'], i, range(max(t0 - 14, 0), min(t0 + 6, 500)))

# gripper action sign statistics
print('\nfraction of steps with a7<0 after step 120: train[0:20] %.4f  target %.4f' % (
    (at[:20, 120:, 7] < 0).mean(), (ag[:, 120:, 7] < 0).mean()))
print('per target episode count of a7<0 after step 120:', (ag[:, 120:, 7] < 0).sum(1))
print('per train  episode count of a7<0 after step 120:', (at[:20, 120:, 7] < 0).sum(1))
print('min a7 after step 120 target:', ag[:, 120:, 7].min(1).round(2))
print('min a7 after step 120 train :', at[:20, 120:, 7].min(1).round(2))

# held-phase g2c reading: train vs target (mean over lifted steps)
def held_mean(o, lifted):
    out = []
    for i in range(o.shape[0]):
        m = lifted[i].astype(bool)
        m[:-1] &= m[1:]
        out.append(o[i, m, 7:10].mean(0) if m.sum() > 20 else [np.nan] * 3)
    return np.array(out)
ht, hg = held_mean(ot[:20], tr['is_success'][:20]), held_mean(og, tg['is_success'])
print('\nheld-phase mean g2c reading, train[0:20]: mean', np.nanmean(ht, 0), 'std', np.nanstd(ht, 0))
print('held-phase mean g2c reading, target     : mean', np.nanmean(hg, 0), 'std', np.nanstd(hg, 0))
print('per-episode held g2c_x train :', ht[:, 0].round(4))
print('per-episode held g2c_x target:', hg[:, 0].round(4))
# finger opening while held (wider/narrower -> cube held at a different place?)
def held_f(o, lifted):
    return np.array([ (o[i, lifted[i].astype(bool), 56] - o[i, lifted[i].astype(bool), 57]).mean() if lifted[i].sum() > 20 else np.nan for i in range(o.shape[0])])
print('held finger gap (qpos0 - qpos1) train :', held_f(ot[:20], tr['is_success'][:20]).round(4))
print('held finger gap (qpos0 - qpos1) target:', held_f(og, tg['is_success']).round(4))
```