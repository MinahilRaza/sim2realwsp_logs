HYPOTHESIS: The target environment changes something about the handle or door that only shows up at contact (lever geometry, contact friction, or door resistance); the policy's hand placement then no longer holds the lever through the turn, so it slips off at about 0.8-1.0 rad.

Run 6 settles the frame: the gripper points straight down and approaches the lever horizontally from the robot side. In training episode 0 the hand collides with the lever at t=19 and lifts it (q goes to -0.065), then recovers. In target the hand passes the same place without any contact and the handle only starts turning at t≈43. That is a contact present in training and absent in target at identical arm states, which is hard to explain by stiffness or friction alone. To separate "handle joint dynamics changed" from "contact geometry changed", I will check for each matched episode how far the handle and hinge had already moved during the bit-identical prefix: if the handle moved under contact identically in both environments before divergence, its joint dynamics are the same. I will also print the gripper axes and both finger pad positions in the handle frame during turning, to see what part of the hand is pushing the lever in each environment.

```python
print('per matched episode: divergence step t0, and motion of handle/hinge inside the identical prefix')
for i in range(20):
    dobs = np.abs(tg['obs'][i] - tr['obs'][i]).max(axis=1)
    t0 = int(np.argmax(dobs > 1e-6))
    o = tr['obs'][i, :t0]
    # which obs dims differ at t0, restricted to door-related
    d0 = tg['obs'][i, t0] - tr['obs'][i, t0]
    print(f'ep {i:2d} t0={t0:3d} prefix: handle range [{o[:,13].min():.5f},{o[:,13].max():.5f}] hinge max {np.abs(o[:,6]).max():.5f} '
          f'| at t0: d(handle q) tr {tr["obs"][i,t0,13]-tr["obs"][i,t0-1,13]:+.5f} tg {tg["obs"][i,t0,13]-tg["obs"][i,t0-1,13]:+.5f} '
          f'| eef(latch frame) {loc_tr[i][t0-1]}')

# gripper axes during turning in handle frame, finger pad positions
def finger_info(d, i, t):
    o = d['obs'][i, t]
    v = d['obs'][i, 0, 3:6] - d['obs'][i, 0, 0:3]; psi = np.arctan2(v[1], v[0]) - PHI0 + o[6]
    c, s = np.cos(psi), np.sin(psi); Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    q = o[13]; cq, sq = np.cos(q), np.sin(q); Ry = np.array([[cq, 0, sq], [0, 1, 0], [-sq, 0, cq]])
    Rw = Rz @ Ry
    Re = quat_to_R(o[52:56])
    A = Rw.T @ Re                       # gripper axes in handle frame (columns x,y,z)
    rel = Rw.T @ (o[49:52] - o[3:6])
    return rel, A, o[60], o[61]
for i in [2, 6]:
    print(f'\nep {i}: t | env | eef in handle frame | gripper y-axis (finger slide) | gripper z-axis (approach) | f1 f2 | q | hinge')
    for t in [45, 55, 65, 80, 100, 120, 140, 160, 180]:
        for nm, d in (('tr', tr), ('tg', tg)):
            rel, A, f1, f2 = finger_info(d, i, t)
            print(f'{t:3d} {nm} rel {rel} yax {A[:,1]} zax {A[:,2]} f {f1:.4f} {f2:.4f} q {d["obs"][i,t,13]:.3f} hinge {d["obs"][i,t,6]:.3f}')
```