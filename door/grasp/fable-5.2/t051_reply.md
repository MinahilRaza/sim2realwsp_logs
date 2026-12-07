HYPOTHESIS: The policy times its advance on the finger-1 reading and assumes the fast training gripper; in the target the fingers open three times slower (0.05 m/s cap) and are weak, so finger 0 butts against the handle and stalls while the policy, reading finger 1 as open, keeps pushing, and later under-commands the pull.

The onset traces are decisive about what needs changing. In target ep14 and ep5 the fingers open symmetrically until finger 0 stops dead (velocity near zero at 0.030 and 0.023) while finger 1 runs on to full opening; the detector switches on within one or two steps of that. But the saved 2.5 cm injection only brings the commanded depth motion to about zero or leaves a mild push (ep14: -10.8, -15.8, then +3 to -7 mm/step), even with the detector saturated. The 4 cm ("gripper reads closed") vector gives a consistent retreat from the first detected step (ep14: +3 to +23; ep5: +9 to +40). In training ep11 the detector is only 0.6-0.8 on, and the 4 cm vector takes the push from about -33 to roughly zero. So injection strength, not detector sharpness, is the limiting factor. Before switching to the 4 cm version I must check its sideways components, since the response also moves the gripper along the finger axis and the handle axis. I will compare the full 3-D response of each variant with the true closed-reading counterfactual in the stuck sets, and check how the lateral command depends on the handle's lateral offset. A lateral command that reverses sign around the centred position would show the sideways motion is a self-limiting centring servo and not a drift.

```python
def disp3(Wd, S, force=False):
    a = forced(Wd, S) if force else a_out(Wd, S)
    return local_disp(a).mean(0)
print('3-D commanded handle-in-gripper displacement (mm/step) [x(+retreat), y, z] in stuck sets')
print('  set   | orig               | saved (2.5cm inj)  | 4cm inj            | TRUE reread+obs 2.5cm closed | TRUE 4cm')
for k_, S in SS.items():
    row = '  %-5s |' % k_
    for Wd in [WORIG_, WFULL_, W40]:
        row += ' %-18s |' % np.array2string(disp3(Wd, S), precision=0, floatmode='fixed')
    for c_ in [0.025, 0.04]:
        S2 = S.copy(); S2[:, 60] = np.maximum(S[:, 60] - c_, 0.0); S2[:, 61] = np.minimum(S[:, 61] + c_, 0.0)
        row += ' %-18s |' % np.array2string(disp3(WRE, S2), precision=0, floatmode='fixed')
    print(row)
# lateral servo: commanded y vs handle lateral offset hl_y, approach states, several finger patterns
def binned_y(O, HL, Wd, f, label):
    t = np.arange(500)[None, :].repeat(O.shape[0], 0)
    m = (t >= 15) & (t < 110) & (O[:, :, 13] < 0.15) & (O[:, :, 13] > -0.1) & (O[:, :, 6] < 0.02)
    S = O[m].copy(); hy = HL[m][:, 1]
    if f is not None: S = with_fingers(S, f[0], f[1])
    dl = local_disp(a_out(Wd, S))
    bins_ = [-0.02, 0.0, 0.006, 0.012, 0.02, 0.035, 0.06, 0.12]
    row = []
    for lo_, hi_ in zip(bins_[:-1], bins_[1:]):
        mm = (hy >= lo_) & (hy < hi_)
        row.append('%+5.0f,%+5.0f,%+5.0f(n%4d)' % ((dl[mm, 0].mean(), dl[mm, 1].mean(), dl[mm, 2].mean(), mm.sum()) if mm.sum() else (np.nan, np.nan, np.nan, 0)))
    print('%-30s' % label, ' | '.join(row))
print('\ncommanded [x,y,z] by lateral offset hl_y bins (mm): -20..0 | 0..6 | 6..12 | 12..20 | 20..35 | 35..60 | 60..120   (TRAIN + TARGET approach states)')
Oall = np.concatenate([Otr, Otg]); HLall = np.concatenate([HLt, HLg])
binned_y(Oall, HLall, WORIG_, None, 'orig, recorded fingers')
binned_y(Oall, HLall, WORIG_, (0.04, -0.04), 'orig, fully open')
binned_y(Oall, HLall, WORIG_, (0.0, 0.0), 'orig, closed (0,0)')
binned_y(Oall, HLall, WFULL_, (0.0, -0.038), 'saved, stuck (0,-.038)')
binned_y(Oall, HLall, W40, (0.0, -0.038), '4cm, stuck (0,-.038)')
binned_y(Oall, HLall, W40, (0.03, -0.039), '4cm, stuck (.03,-.039)')
```