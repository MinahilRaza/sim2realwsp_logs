HYPOTHESIS: The target cube is larger (half side about 2.4-2.5 cm against 2.0-2.2 cm); the policy descends with a lateral offset and an opening that just cleared the training cube, so in the target a finger lands on the top of the larger cube (episode 2), and when it does grasp, the hold is lower and less secure, so the cube is later dropped.

The fine trace of target episode 2 shows the order of events: at t=77 the cube is displaced and joint velocities drop sharply (joint 1 from 0.158 to 0.108 rad/s) while the grip site is still 3.4 cm above the cube centre, and the close command fires only after that. So a finger collides with the top of the taller, wider cube, and the close is the policy's reaction to the contact, at the wrong height. Across matched episodes the first close happens at a higher end-effector height in the target when the cube is touched early (episodes 2, 6, 16, 18 have contact and close at the same step, around 0.856 m), while the uneventful episodes close at nearly the same height as in training. That explains the failed and delayed grasps but not the drops after a successful lift (episodes 10 and 15, and the shortened holds in 1 and 3). Next I will trace those hold phases: cube height, cube position relative to the grip site, finger opening and the gripper and arm actions up to the drop. If the cube slides down between the fingers while the gripper command is intermittently open or weak, the hold failure is a grip-force issue under a heavier cube; if the arm itself sinks, it is a load issue on the arm.

```python
ts2 = [80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 240, 260, 280, 300, 330, 360, 400, 440, 470, 499]
def summarize2(o, a, s, label, ts):
    print(label)
    print('   t  cube_z  eef_z  g2c_x   g2c_y   g2c_z   fing0   fing1   open   a7    a[0:7]                                          lifted')
    for t in ts:
        print('  %3d  %.4f %.4f %+.4f %+.4f %+.4f %+.4f %+.4f %.4f %+.2f  %s  %d' % (
            t, o[t, 2], o[t, 47], o[t, 7], o[t, 8], o[t, 9], o[t, 56], o[t, 57], o[t, 56] - o[t, 57], a[t, 7],
            np.array2string(a[t, :7], precision=2, floatmode='fixed', sign='+'), int(s[t])))
summarize2(tg['obs'][10], tg['actions'][10], tg['is_success'][10], '--- TARGET ep 10 (succ %d)' % tg['success'][10], ts2)
summarize2(tg['obs'][15], tg['actions'][15], tg['is_success'][15], '--- TARGET ep 15 (succ %d)' % tg['success'][15], ts2)

# when is the cube lost in target episodes? list transitions lifted->not lifted
print()
for e in range(20):
    s = tg['is_success'][e].astype(int)
    ch = np.where(np.diff(s) != 0)[0] + 1
    s2 = tr['is_success'][e].astype(int)
    ch2 = np.where(np.diff(s2) != 0)[0] + 1
    print('ep %2d target transitions at' % e, list(ch), '| train transitions at', list(ch2))
```