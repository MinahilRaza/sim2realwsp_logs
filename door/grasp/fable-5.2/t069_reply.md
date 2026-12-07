HYPOTHESIS: The policy relies on finger force to finish opening while its fingertip is already touching the handle; the target gripper is too weak for that, so finger 0 stalls under the arm's forward push while the policy, reading finger 1 as open, keeps pushing, and later it under-commands the pull because the hold reading looks like an empty gripper.

The attribution shows the closed-gripper reaction cannot be split by pathway. Its depth effect is spread over many layer-1 units (the top 10 carry only a quarter of it), and within nearly every unit the depth component comes with the same sideways and along-handle components (for example unit 229: +4.7, -2.8, -2.6). A strict depth-dominant mask keeps only a third of the retreat and still carries a -0.4 ratio along the handle. So the network has one retreat direction in joint space, and it is not pure gripper-frame depth. Both attempts at a depth-only reaction have therefore failed, one on output saturation and one on this coupling. Before I decide how much to trust any retreat-based fix, I should test the assumption behind my worry: that positions further along the handle than about -8 mm are physically blocked. The recorded data can map the obstacle directly. I will take every entry-phase state in both data sets and tabulate the smallest depth ever reached in each cell of sideways and along-handle offset, separately for nearly open and less open fingers. If low along-handle cells never go deeper than about 40 mm while neighbouring cells reach 20 mm, the blocked zone is real and the drift matters; if they do reach small depths, my concern is overstated.

```python
Oall_ = np.concatenate([Otr, Otg]); HLall_ = np.concatenate([HLt, HLg])
t_all = np.arange(500)[None, :].repeat(Oall_.shape[0], 0)
entry_m = (Oall_[:, :, 13] < 0.3) & (Oall_[:, :, 13] > -0.6) & (Oall_[:, :, 6] < 0.02) & (t_all > 25)
def occ(mask, label, zb=(-16, -12, -10, -9, -8, -7, -6, -4, 0, 5, 20), yb=(-12, -4, 0, 4, 8, 12, 16, 22, 40)):
    hx = 1000 * HLall_[:, :, 0][mask]; hy = 1000 * HLall_[:, :, 1][mask]; hz = 1000 * HLall_[:, :, 2][mask]
    print('\n%s : n=%d ; cell = min depth hl_x (mm) [count]; rows hl_z, cols hl_y' % (label, mask.sum()))
    print('  z \\ y     ' + ''.join('%12s' % ('%d..%d' % (a, b)) for a, b in zip(yb[:-1], yb[1:])))
    for z0, z1 in zip(zb[:-1], zb[1:]):
        row = '  %4d..%-4d ' % (z0, z1)
        for a, b in zip(yb[:-1], yb[1:]):
            m = (hy >= a) & (hy < b) & (hz >= z0) & (hz < z1)
            row += ('%6.0f[%4d]' % (hx[m].min(), m.sum())) if m.sum() else '      -     '
        print(row)
openm = entry_m & (Oall_[:, :, 60] > 0.036) & (Oall_[:, :, 61] < -0.036)
occ(openm, 'fingers open (f0>0.036, f1<-0.036), entry phase')
partm = entry_m & (Oall_[:, :, 60] > 0.015) & (Oall_[:, :, 60] <= 0.036) & (Oall_[:, :, 61] < -0.015)
occ(partm, 'finger0 part open (0.015-0.036), entry phase')
# after entry (handle inside gripper, any handle angle): where does the handle sit along z and y?
insm = (HLall_[:, :, 0] < 0.02) & (Oall_[:, :, 6] < 0.3) & (t_all > 40)
print('\nhandle inside gripper (hl_x<20mm): hl_z quantiles (mm)', np.round(1000 * np.quantile(HLall_[:, :, 2][insm], [0, .01, .05, .5, .95, .99, 1]), 1), '| hl_y quantiles', np.round(1000 * np.quantile(HLall_[:, :, 1][insm], [0, .01, .05, .5, .95, .99, 1]), 1), 'n', insm.sum())
```