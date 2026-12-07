HYPOTHESIS: The policy times its lateral approach and advance for the fast training gripper; in the target the fingers open three times slower (0.05 m/s cap) and are weak, so finger 0 gets pinned beside the handle or butts on its face while the policy, reading finger 1 as open, keeps pushing, and later under-commands the pull.

The cached gripper-frame array uses the eef_quat slice (52:56), and with that slice the displacement is now consistent. The linearised joint map predicts real 8-step motions of about 52 mm with a 6.7 mm error, so it is usable for probes of a few centimetres and only rough at 10 cm. I rerun the displaced-state probe with the corrected frame, along the retreat path the response itself commands (back in depth, sideways, along the handle). The check is the same as before: with stuck fingers the edited policy should keep backing off, and with fully open fingers it should command advance in depth and a sideways motion that returns toward the centred position.

```python
path_dir = np.array([1.0, -0.9, -0.6])
bases = {'tg9@100': Otg[9, 100], 'tg7@60': Otg[7, 60], 'tg5@100': Otg[5, 100], 'tg14@60': Otg[14, 60], 'tr9@60': Otr[9, 60]}
finger_sets = {'recorded': None, 'half': (0.02, -0.039), 'open': (0.04, -0.04)}
for bn, o in bases.items():
    print('\nbase', bn, 'hl(mm)', (1000 * h_local(o[None], SLQ)[0]).round(0), 'fingers', o[60:62].round(3))
    print('   s(cm) hl[x y z]mm | 4cm-edit cmd [x y z] a7: recorded fingers | finger0 half (.02,-.039) | fully open | (orig, fully open) | (orig, both closed)')
    for s_ in [0.0, 0.01, 0.02, 0.04, 0.07, 0.10]:
        o2 = displace(o, s_ * path_dir)
        hl2 = 1000 * h_local(o2[None], SLQ)[0]
        row = '   %4.1f [%4.0f %4.0f %4.0f] |' % (100 * s_, hl2[0], hl2[1], hl2[2])
        for fn_, f in finger_sets.items():
            S = o2[None].copy()
            if f is not None: S = with_fingers(S, f[0], f[1])
            a = a_out(W40, S); c = local_disp(a)[0]
            row += ' [%+4.0f %+4.0f %+4.0f] %+.1f |' % (c[0], c[1], c[2], np.clip(a[0, 7], -1, 1))
        for f in [(0.04, -0.04), (0.0, 0.0)]:
            S = with_fingers(o2[None].copy(), f[0], f[1]); c = local_disp(a_out(WORIG_, S))[0]
            row += ' ([%+4.0f %+4.0f %+4.0f])' % (c[0], c[1], c[2])
        print(row)
# pure lateral overshoot probe at standoff depth: open fingers, vary hl_y
print('\nlateral probe with OPEN fingers (4cm edit == orig there): base displaced to depth +2cm, then dy')
for bn in ['tg9@100', 'tg5@100']:
    o = bases[bn]
    for dy in [0.0, -0.02, -0.04, -0.06, -0.08]:
        o2 = displace(o, np.array([0.02, dy, -0.01]))
        S = with_fingers(o2[None].copy(), 0.04, -0.04); c = local_disp(a_out(W40, S))[0]
        print('   %s dy %+.0f mm -> hl %s cmd [%+4.0f %+4.0f %+4.0f]' % (bn, 1000 * dy, (1000 * h_local(o2[None], SLQ)[0]).round(0), c[0], c[1], c[2]))
```