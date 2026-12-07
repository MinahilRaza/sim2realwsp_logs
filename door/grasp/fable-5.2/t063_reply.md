HYPOTHESIS: The policy times its lateral approach and advance for the fast training gripper; in the target the fingers open three times slower (0.05 m/s cap) and are weak, so finger 0 gets pinned beside the handle or butts on its face while the policy, reading finger 1 as open, keeps pushing, and later under-commands the pull.

The joint table sharpens the picture of what a successful entry needs. Of 111 successful entries none has an along-handle offset below -9 mm and only two lie between -9 and -7.5, while all five blocked-short states sit at -7.8 to -10.8 mm with a sideways offset of 5 mm or more. The resolved jams agree: the two that released high (target ep7 at 0 mm and ep9 at +15 mm) entered, and the two that released low (training ep9 at -11.8 and ep56 at -9.6) ended blocked. So the gripper normally enters only 2-3 mm from a blocked zone on the handle-base side, and the closed-gripper response I inject drifts toward that side at about -25 mm/step commanded. That is a concrete liability of the current edit. Before deciding how to deal with it, I need to know whether the policy has a restoring servo along the handle: I will displace recorded states along that axis only, at fixed depth and sideways offset, and read the along-handle command with open, stuck and closed finger readings. A clearly restoring command with open fingers would mean the drift gets corrected on the way back in; a weak or non-restoring one means the injected response itself needs its along-handle component reduced.

```python
def zprobe(o, Wd, f, dzs, dx=0.0, dy=0.0):
    out_ = []
    for dz in dzs:
        o2 = displace(o, np.array([dx, dy, dz]))
        S = o2[None].copy()
        if f is not None: S = with_fingers(S, f[0], f[1])
        out_.append(local_disp(a_out(Wd, S))[0])
    return np.array(out_)
dzs = [-0.03, -0.02, -0.01, 0.0, 0.01, 0.02]
bases3 = {'tg5@50 jam': Otg[5, 50], 'tg14@54 jam': Otg[14, 54], 'tg9@100 deep': Otg[9, 100], 'tg7@60 deep': Otg[7, 60], 'tr9@150 blocked': Otr[9, 150], 'tr34@150 blocked': Otr[34, 150],
          'tg2@50 normal': Otg[2, 50], 'tr0@48 normal': Otr[0, 48]}
for bn, o in bases3.items():
    hl0 = 1000 * h_local(o[None], SLQ)[0]
    print('\n%s  hl(mm) %s fingers %.3f %.3f' % (bn, hl0.round(1), o[60], o[61]))
    print('   resulting hl_z(mm):          ' + ' '.join('%14.0f' % (hl0[2] + 1000 * dz) for dz in dzs))
    for lab, Wd, f in [('edit, open fingers', Wnew, (0.04, -0.04)), ('edit, recorded fingers', Wnew, None), ('orig, closed fingers', WORIG_, (0.0, 0.0))]:
        r = zprobe(o, Wd, f, dzs)
        print('   %-24s [x y z]: ' % lab + ' '.join('[%+3.0f %+3.0f %+3.0f]' % tuple(v_) for v_ in r))
    r = zprobe(o, Wnew, (0.04, -0.04), dzs, dx=0.02)
    print('   %-24s [x y z]: ' % 'edit, open, 2cm back' + ' '.join('[%+3.0f %+3.0f %+3.0f]' % tuple(v_) for v_ in r))
```