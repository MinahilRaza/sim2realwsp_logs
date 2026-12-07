HYPOTHESIS: The policy times its lateral approach and advance for the fast training gripper; in the target the fingers open three times slower (0.05 m/s cap) and are weak, so finger 0 gets pinned beside the handle or butts on its face while the policy, reading finger 1 as open, keeps pushing, and later under-commands the pull.

The traces separate two jam types with the same origin. In a deep jam (training episodes 9 and 56, target 7 and 9) the closed gripper arrives sideways and finger 0 is pinned at the handle's side from the first step of opening; in training ep9 it freed after only about 2 mm of depth retreat. In a frictional jam (target 5 and 14, training 11) a part-open finger 0 butts on the handle face under the arm's push. After release, training episodes 9 and 56 fail in a different way, with fully open fingers blocked about 4 cm short, which the lag detector cannot see. The 4 cm injection responds within one or two steps of jam onset in every case. I also considered adding a finger-velocity term so the detector switches off once finger 0 is moving, but rejected it on reasoning: in a single linear unit it would fire falsely when finger 0 closes during a normal grasp. The remaining worry is the deep jam in the target, where the response stays on for the roughly 14 steps finger 0 needs to open, moving the arm perhaps 8-10 cm back and sideways. I will now probe that directly: displace recorded jam states along the retreat path using the data-fitted joint-to-gripper-frame map (a linearised kinematic shift, not a simulation) and read the edited policy's commands there with fingers stuck, half open and fully open. If the open-finger command points back toward the handle (advance in depth, centring sideways) across the displaced range, recovery from the excursion is plausible.

```python
Jp = np.linalg.pinv(J)            # (3,7): dq = dhl @ Jp  (minimal-norm joint change for a desired handle-in-gripper displacement)
print('check J @ Jp ~ I:', np.round(J.T @ Jp.T, 3).tolist() if False else np.round(Jp @ J, 3).tolist())
def displace(o, dhl):
    # linearised kinematic shift of one observation: handle-in-gripper position changes by dhl (m)
    o2 = o.copy()
    dq = dhl @ Jp
    q = o[14:21] + dq
    o2[14:21] = q; o2[21:28] = np.cos(q); o2[28:35] = np.sin(q)
    R = quat_to_R(o[56:60])
    deef = -R @ dhl                      # world displacement of the gripper (handle fixed, orientation change ignored)
    o2[49:52] = o[49:52] + deef
    o2[10:13] = o[10:13] - deef
    o2[7:10] = o[7:10] - deef
    o2[35:49] = 0.0                      # joint vel/acc ~ 0
    return o2
# sanity: h_local of displaced obs changes by dhl
o = Otg[9, 100]; d_ = np.array([0.02, -0.01, 0.005])
print('h_local before', h_local(o[None])[0].round(4), 'after', h_local(displace(o, d_)[None])[0].round(4))
path_dir = np.array([1.0, -1.0, -0.6])     # retreat path direction in gripper frame (x back, y sideways, z along handle), per unit x
bases = {'tg9@100': Otg[9, 100], 'tg7@60': Otg[7, 60], 'tg5@100': Otg[5, 100], 'tg14@60': Otg[14, 60], 'tr9@60': Otr[9, 60]}
finger_sets = {'as recorded(stuck)': None, 'f0 half (.02,-.039)': (0.02, -0.039), 'open (.04,-.04)': (0.04, -0.04)}
for bn, o in bases.items():
    print('\nbase', bn, 'hl', h_local(o[None])[0].round(3), 'fingers', o[60:62].round(3))
    print('   retreat s(cm) -> resulting hl [x,y,z] mm | cmd [x y z] a7 for: recorded fingers | finger0 half open | fully open      (4cm edit; original in parentheses for fully open)')
    for s_ in [0.0, 0.01, 0.02, 0.04, 0.07, 0.10]:
        o2 = displace(o, s_ * path_dir)
        hl2 = 1000 * h_local(o2[None])[0]
        row = '   s=%4.1f hl[%4.0f %4.0f %4.0f] |' % (100 * s_, hl2[0], hl2[1], hl2[2])
        for fn_, f in finger_sets.items():
            S = o2[None].copy()
            if f is not None: S = with_fingers(S, f[0], f[1])
            a = a_out(W40, S); c = local_disp(a)[0]
            row += ' [%+4.0f %+4.0f %+4.0f] %+.1f |' % (c[0], c[1], c[2], np.clip(a[0, 7], -1, 1))
        S = with_fingers(o2[None].copy(), 0.04, -0.04); c = local_disp(a_out(WORIG_, S))[0]
        row += ' ([%+4.0f %+4.0f %+4.0f])' % (c[0], c[1], c[2])
        print(row)
```