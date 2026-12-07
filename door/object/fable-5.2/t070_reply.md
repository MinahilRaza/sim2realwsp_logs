HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The notes are updated and the V4 edit is saved. The prediction that matters most, the clearance of the door-side finger as it passes the lever tip, has a margin of only 1-2 mm for the tightest episodes, so it is sensitive to where exactly the short lever ends: my estimate of -20 mm relative to the handle site came from the voxel-carving analysis before the restart, with a stated transition at -18 to -21 mm. Since a 2 mm error would matter for about 5% of episodes, I want to re-derive the tip position with a finer look before finalising the shift size. I will print the carving helpers to see their resolution and assumptions, then rerun them at fine resolution near the tip in the next step. If the refined estimate stays within -19 to -21 mm, a 45 mm shift is confirmed; if the tip is nearer -17 or -23 mm, I adjust the shift accordingly.

```python
for f in [carve, xsec, first_contact, contact_report]:
    print(src(f)[:3000]); print('-----')
print("VOX range:", VOX.min(0), VOX.max(0), "| gx", gx[:3], gx[-3:], len(gx), "| gy", gy[:3], gy[-1], len(gy), "| gz", gz[:3], gz[-1], len(gz))
print("C_tg/C_tr shapes", C_tg.shape, C_tr.shape, "dtype", C_tg.dtype, "| nominal sum", nominal.sum())
```