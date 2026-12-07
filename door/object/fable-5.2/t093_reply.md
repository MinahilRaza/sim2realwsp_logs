HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 92 raises an issue I had only partly looked at before. If the handle base is the nominal 25 mm-radius cylinder at the latch axis (remembered robosuite geometry, not verified from data), then with the realised V4 shift the hand model dips into it in the pull phase: 52% of pull states have negative clearance (median -0.25 mm, 5th percentile -4.7 mm, 92 of 94 episodes) and 16% of hold states. V10 adds a few percent of slightly negative states in the turn (minimum -4.7 mm). Unshifted training keeps at least 24 mm in every phase.

So a full 45 mm shift, which reproduces the habitual geometry relative to the lever tip, does not quite fit between the short tip and the base. A blocked hand would probably just rest against the base (it sits on the handle axis, so pressing on it neither turns the handle nor moves the door), but I should not rely on that without understanding the geometry.

Before deciding whether to reduce the shift, I need to know which part of the hand comes close and how the hand sits relative to the lever in each phase. This run prints the per-part clearance (palm, door-side finger, outer finger) by phase for V4, plus the hand origin, grip site and approach-axis direction in the lever frame at representative approach, mid-turn, pull and hold states. If only the palm corner is involved in the pull and hold, a modest reduction of the shift restores clearance; if the fingers are involved in the turn, the trade-off against hook depth is tighter.

```python
def part_table(df, tag):
    ph = {'approach |q|<0.1,h<.05': (df.q.abs() < 0.1) & (df.h < 0.05), 'turn q 0.1-0.5': (df.q >= 0.1) & (df.q < 0.5) & (df.h < 0.05), 'turn q 0.5-0.9': (df.q >= 0.5) & (df.q < 0.9) & (df.h < 0.05),
          'turn q 0.9-1.13': (df.q >= 0.9) & (df.q < 1.13) & (df.h < 0.05), 'pull .05<h<.3': (df.h >= 0.05) & (df.h < 0.3), 'hold h>.3': df.h >= 0.3}
    rows = []
    for pn, mk in ph.items():
        r = dict(phase=pn)
        for part in ('palm', 'f1', 'f2'):
            c = df[part][mk]; c = c[np.isfinite(c)]
            r[part + ' p05'] = c.quantile(0.05) if len(c) else np.nan; r[part + ' med'] = c.median() if len(c) else np.nan; r[part + ' frac_in_y'] = len(c) / max(int(mk.sum()), 1)
        rows.append(r)
    print(tag); print(pd.DataFrame(rows).round(1).to_string())
part_table(C0, 'TRAIN recorded: clearance to assumed base cylinder by hand part (mm)')
part_table(C4, 'V4 shift: clearance by hand part (mm)')

# hand pose in the lever frame (x = along lever from site, + toward tip; y = door normal; z = perpendicular in door plane)
rows = []
for i in succ_tr[:40]:
    o = TR['obs'][i]; Rw_ = handle_frames(TR, i); Re = quat_to_R_batch(o[:, 52:56])
    Aax = np.einsum('tji,tjk->tik', Rw_, Re)
    grip = np.einsum('tji,tj->ti', Rw_, o[:, 49:52] - o[:, 3:6])
    orig = grip - 0.097 * Aax[:, :, 2]
    q = o[:, 13]; hh2 = o[:, 6]; d = np.linalg.norm(o[:, 10:13], axis=1)
    for pn, mk in (('approach (d<0.03,|q|<0.05)', (d < 0.03) & (np.abs(q) < 0.05) & (hh2 < 0.02)), ('mid-turn q 0.5-0.7', (q > 0.5) & (q < 0.7) & (hh2 < 0.05)), ('late turn q 0.9-1.13', (q > 0.9) & (q < 1.13) & (hh2 < 0.05)),
                   ('pull .05<h<.3', (hh2 >= 0.05) & (hh2 < 0.3)), ('hold h>.3', hh2 >= 0.3)):
        if mk.sum() == 0: continue
        rows.append(dict(phase=pn, grip_x=grip[mk, 0].mean() * 1e3, grip_y=grip[mk, 1].mean() * 1e3, grip_z=grip[mk, 2].mean() * 1e3, orig_x=orig[mk, 0].mean() * 1e3, orig_y=orig[mk, 1].mean() * 1e3, orig_z=orig[mk, 2].mean() * 1e3,
                         appr_x=Aax[mk, 0, 2].mean(), appr_y=Aax[mk, 1, 2].mean(), appr_z=Aax[mk, 2, 2].mean(), handx_x=Aax[mk, 0, 0].mean(), handx_z=Aax[mk, 2, 0].mean(), slide_y=Aax[mk, 1, 1].mean()))
dfp = pd.DataFrame(rows).groupby('phase', sort=False).mean()
print(dfp.round(2).to_string())
print('PALM pts extent (hand frame, mm):', np.round(PALM.min(0) * 1e3, 1), np.round(PALM.max(0) * 1e3, 1), '| finger pts extent:', np.round(FU.min(0) * 1e3, 1), np.round(FU.max(0) * 1e3, 1))
```