HYPOTHESIS: The target cube is about 17% larger and 4.8 times heavier; three effects of modest size add up to a hover about 1 cm lower (load against the policy's finite-gain height feedback, posture following the wider finger opening, cube sitting lower in the fingers), which leaves the cube at the edge of the 0.84 m success height; in addition the policy approaches with a lateral offset that the 4.2 cm training cube tolerated but the 4.9 cm cube does not, so a finger sometimes lands on the cube during descent.

The comparison separates the candidates clearly. A lift boost attached to grasp-mode unit 125 along the measured load vector raises the predicted hover by 3.4 mm per multiple of the load difference, in every target episode (range 2.9-4.3 mm), with reach actions changed by less than 0.002. At four times the load difference the predicted target cube height is 0.864 m on average, equal to the training level, with a minimum of 0.854 m and no episode below 0.85 m. Scaling unit 125's own output column lifts as well but drags the hand 19 mm sideways. Finger recalibration recovers only 3 mm and changes reach actions by 0.06-0.10. An ungated bias gives the same hover as the gated boost but changes reach actions 25-90 times more. Scaling the lifting rows does not raise the hover at all and the solver does not converge for it. So the gated boost is the main fix, and I will record this in the notes. Before saving it, I want to understand the second failure, since after the hover fix it is the remaining target-specific loss. I will test whether early finger contact is predicted by the lateral offset between grip site and cube along the finger closing axis just before descent, relative to the clearance left by the cube's width at its orientation, using the end-effector and cube quaternions.

```python
with open('/work/notes.md', 'a') as f:
    f.write(r"""
## Runs 10-20
- Joint-space equilibrium model validated: K = -d(mean clipped arm action)/dq on hold states (consistent shift via Jacobian).
  Predicted train->target shift from load + finger reading: dq = [.006 .040 -.006 .056 -.005 -.014 .007], eef (11.4,-2.6,-8.6) mm
  OBSERVED: dq = [.005 .042 -.005 .057 -.005 -.013 .008], eef (11.7,-2.2,-9.3) mm.  Load alone = -3.2 mm; rest = finger reading.
- Hold posture is linear in finger opening reading: per mm of opening, hand +0.73 mm x and -0.37 mm z (sweep 2..8 cm).
- h1 unit 125 = grasp-mode unit (reach -0.97..-0.99, carry +0.99 train / +0.94 target; >=0.90 gate in every target ep).
  It is the #1 unit for the reach->carry switch of lift command (+0.124 of 0.867); unit 64 is #2 (mirror).
  W2[:7,125] = [-.027 -.132 -.036 -.041 .034 .018 -.004], cosine with load vector 0.66.
- d_load (extra standstill action target-train) = [0.0004 -0.0928 -0.0058 0.0473 -0.0003 0.0461 -0.002].
- Candidate comparison (per-episode equilibrium solver; target cube_z mean/min now 0.8505/0.8388, train 0.8629):
  A1 unit125 boost f=k*d_load: +3.4 mm per k. k=4: target 0.8641/0.8542, train +13.3 mm; reach |da| < 0.002.   <-- best
  A3 scale column 125 x3: +14.9 mm but dx -18.6 mm.  B finger recal: +3 mm, reach |da| 0.06-0.10.
  C ungated b2: same hover, reach |da| 0.036 (k=4).  D rows 1,3,5 x1.5/2: no lift (+1.1/+0.3 mm), solver not converging.
- Train failures (9/100) are all 'lifted then lost' (edge/top grasps creeping out). Target: 2 held-but-low, 1 never lifted, 2 lucky.
""")

def quat_to_mat(q):   # q = (x, y, z, w), arrays [..., 4]
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                  np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                  np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)
    return R

# which eef-frame axis is the finger closing axis? During closing the cube gets centred along it; check which axis is horizontal & consistent
R0 = quat_to_mat(tr['obs'][:, 70, 48:52])
print('eef frame axes in world at t=70 (mean over train eps): x', R0[:, :, 0].mean(0).round(2), ' y', R0[:, :, 1].mean(0).round(2), ' z', R0[:, :, 2].mean(0).round(2))
Rs = quat_to_mat(tr['obs'][:, 70, 52:56])
print('eef site frame axes: x', Rs[:, :, 0].mean(0).round(2), ' y', Rs[:, :, 1].mean(0).round(2), ' z', Rs[:, :, 2].mean(0).round(2))

# empirical: during closing the cube is pushed along the closing axis. Use successful train eps: displacement of cube between t_move and first lift
disp = []
for e in range(100):
    fl = cl_tr.first_lift[e]; tm = ph_tr[4][e]
    if fl > 0 and fl < 130 and tm < fl:
        d = tr['obs'][e, fl, 0:2] - tr['obs'][e, tm - 1, 0:2] - (tr['obs'][e, fl, 45:47] - tr['obs'][e, tm - 1, 45:47])   # cube motion relative to hand
        disp.append(d)
disp = np.array(disp)
print('cube displacement relative to hand during closing (world x,y): mean abs', np.abs(disp).mean(0).round(4), ' -> closing pushes mostly along', 'y' if np.abs(disp).mean(0)[1] > np.abs(disp).mean(0)[0] else 'x')

def approach_table(o, a, ph, cl):
    rows = []
    for e in range(o.shape[0]):
        tm = int(ph[4][e]); tc = int(cl.t_close[e])
        t0 = max(min(tm, tc) - 2, 20)
        g = o[e, t0, 7:10]
        yaw_c = 2 * np.arctan2(o[e, t0, 5], o[e, t0, 6])                    # cube yaw from quat (x,y,z,w)
        R = quat_to_mat(o[e, t0, 48:52])
        rows.append(dict(ep=e, t0=t0, cube_x=o[e, t0, 0], cube_y=o[e, t0, 1], g2c_x=g[0], g2c_y=g[1], g2c_z=g[2], eef_z=o[e, t0, 47], yaw_c=yaw_c,
                         half=np.median(o[e, 20:40, 2]) - 0.8, early=int(cl.early_contact[e]), first_lift=int(cl.first_lift[e]), kind=cl.kind[e]))
    return pd.DataFrame(rows)
ap_tr = approach_table(tr['obs'], tr['actions'], ph_tr, cl_tr); ap_tg = approach_table(tg['obs'], tg['actions'], ph_tg, cl_tg)
print('\ntrain: corr(g2c_y, cube_y) %.3f slope %.3f | corr(g2c_x, cube_x) %.3f slope %.3f' % (np.corrcoef(ap_tr.g2c_y, ap_tr.cube_y)[0, 1], np.polyfit(ap_tr.cube_y, ap_tr.g2c_y, 1)[0], np.corrcoef(ap_tr.g2c_x, ap_tr.cube_x)[0, 1], np.polyfit(ap_tr.cube_x, ap_tr.g2c_x, 1)[0]))
print('train |g2c_y| before contact: early-contact eps mean %.4f (n=%d) vs others %.4f' % (ap_tr.g2c_y.abs()[ap_tr.early == 1].mean(), (ap_tr.early == 1).sum(), ap_tr.g2c_y.abs()[ap_tr.early == 0].mean()))
print('target |g2c_y| before contact: early-contact eps mean %.4f (n=%d) vs others %.4f' % (ap_tg.g2c_y.abs()[ap_tg.early == 1].mean(), (ap_tg.early == 1).sum(), ap_tg.g2c_y.abs()[ap_tg.early == 0].mean()))
print('\nTARGET approach table:'); print(ap_tg.round(4).to_string(index=False))
```