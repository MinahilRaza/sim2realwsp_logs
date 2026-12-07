HYPOTHESIS: In the target environment the gripper ends up engaging the handle differently (about 1-3 cm farther out along the door normal, with a narrower finger gap) and slips off partway through the turn; the physical cause of this different engagement is still unknown.

Run 5 shows that in training the grip site sits about 1 cm from the lever centre in the door-normal direction during the whole turn, with a finger gap of 0.06-0.07 m shrinking to 0.04 m. In target it sits 2-4 cm away with a gap of only 0.02-0.05 m, so the handle is not held the same way. The latch release relation looks alike in both: the hinge only starts opening once the handle exceeds about 1.0-1.1 rad. The contact in training episode 0 at t=19 puzzles me because the grip site is 11 cm in front of the handle there, so I need to check my frame conventions against world coordinates and look closely at that event (gripper orientation, actions, finger state). I will print world positions and the frame axes, then step through episode 0 in both environments around first contact, to work out what touches what.

```python
i = 0
o = tr['obs'][i]
v = o[0, 3:6] - o[0, 0:3]; psi0 = np.arctan2(v[1], v[0]) - PHI0
c, s = np.cos(psi0), np.sin(psi0)
print('ep0 t=0 world: door_pos', o[0, 0:3], 'handle_pos', o[0, 3:6], 'eef_pos', o[0, 49:52])
print('latch frame axes in world: x(lever)=', np.array([c, s, 0]), ' y(normal)=', np.array([-s, c, 0]))
print('handle sticks out along -y_local =', -np.array([-s, c, 0]), ' (should point toward robot/eef start)')
print('eef - handle at t=0:', o[0, 49:52] - o[0, 3:6])
print('eef quat t=0', o[0, 52:56], 'site quat', o[0, 56:60])

def quat_to_R(q):  # xyzw
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
Rz0 = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
print('\nstep-by-step ep0, train vs target: eef in latch frame (handle not rotated), gripper z-axis in latch frame, fingers, handle q, actions')
for t in list(range(14, 34, 1)) + list(range(34, 70, 3)):
    line = f'{t:3d}'
    for d in (tr, tg):
        o = d['obs'][i, t]
        rel = Rz0.T @ (o[49:52] - o[3:6])
        Re = quat_to_R(o[52:56])
        zax = Rz0.T @ Re[:, 2]
        line += f' | rel {rel[0]:6.3f} {rel[1]:6.3f} {rel[2]:6.3f} zax {zax[0]:5.2f} {zax[1]:5.2f} {zax[2]:5.2f} f {o[60]:.4f} {o[61]:.4f} q {o[13]:6.3f} a7 {d["actions"][i, t, 7]:5.2f}'
    print(line)
```