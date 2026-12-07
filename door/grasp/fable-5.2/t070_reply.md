HYPOTHESIS: The policy relies on finger force to finish opening while its fingertip is already touching the handle; the target gripper is too weak for that, so finger 0 stalls under the arm's forward push while the policy, reading finger 1 as open, keeps pushing, and later it under-commands the pull because the hold reading looks like an empty gripper.

The occupancy map shows the blocked zone is real and where it lies. With open fingers, cells below about -9 mm along the handle with a sideways offset under 12 mm never get deeper than 38-43 mm (465 states), while cells at or above -8 mm reach full depth. The frictional jam positions (sideways about 12 mm, along-handle about -6 mm) are in cells where open fingers do get in. So the right reaction to a jam is to stay put sideways and along the handle, take the forward push off, and let finger 0 finish opening; sweeping toward the centre and the base, as the closed-gripper reaction does, moves into the blocked cells. That settles the choice against the saved 4 cm injection and against any closed-reading injection. A depth-only relief at the output remains the candidate; it failed in my emulation only because the raw outputs were saturated (main depth joint at +1.8 to +2.6 before clipping). A larger relief would cancel that, and where it over-shoots the result is a pure depth back-off with no sweep, which the map says is harmless. I will emulate several relief sizes on all jam sets, with the veto for a pinned-closed finger, and check the net depth, sideways and along-handle commands. The target outcome is depth near zero or mildly positive in the persistent jams, a bounded depth-only retreat in the brief ones, and unchanged other axes.

```python
def emu_relief(S, kappa, DXm=0.033, da7=-0.6, veto_thr=0.005, veto_w=0.0015, base=None):
    base = WRE_ if base is None else base
    pre_out = policy_forward(base, S)[5]
    gA = gate_val(Wnew, S)
    gB = 0.5 * (1 + np.tanh((veto_thr - S[:, 60]) / veto_w))
    gC = 0.5 * (1 + np.tanh(3.0 * (2 * (gA - gB) - 1)))
    dA = np.concatenate([kappa * DXm * ux / 0.05, [da7]])
    return np.clip(pre_out + gC[:, None] * dA[None, :], -1, 1), gC, pre_out
sets_ = {'tg5 (persist)': Otg[5][det_tg[5] > 0.5], 'tg14 (persist)': Otg[14][det_tg[14] > 0.5], 'tr11 (persist)': Otr[11][det_tr[11] > 0.5], 'tg6 (brief)': Otg[6][det_tg[6] > 0.5], 'tg16 (brief)': Otg[16][det_tg[16] > 0.5],
         'tg18/19 (brief)': np.concatenate([Otg[18][det_tg[18] > 0.5], Otg[19][det_tg[19] > 0.5]]), 'tr53 (brief)': Otr[53][det_tr[53] > 0.5], 'tg7 (pinned)': Otg[7][det_tg[7] > 0.5], 'tg9 (pinned)': Otg[9][det_tg[9] > 0.5], 'tr9 (pinned)': Otr[9][det_tr[9] > 0.5]}
print('pre-clip arm outputs of reread-only policy (mean per joint) and net commanded [x y z] mm/step, a7, for relief size kappa (x 33 mm/step nominal)')
for k_, S in sets_.items():
    a0, g0, pre = emu_relief(S, 0.0)
    row = '%-16s n=%3d gate %.2f pre-clip %s | k=0 %s' % (k_, len(S), emu_relief(S, 1.0)[1].mean(), pre[:, :7].mean(0).round(1), local_disp(a0).mean(0).round(0))
    for kap in [1.0, 1.5, 2.0, 2.5, 3.0]:
        a, g, _ = emu_relief(S, kap)
        d = local_disp(a)
        row += ' | k=%.1f %s[%.2f]' % (kap, d.mean(0).round(0), (d[:, 0] > -5).mean())
    print(row)
# onset behaviour for the two target failures at kappa 2.0 and 2.5
for e, t0, t1 in [(14, 48, 66), (5, 42, 58)]:
    S = Otg[e, t0:t1:2]
    out_ = {kap: emu_relief(S, kap) for kap in [2.0, 2.5]}
    print('target ep%d onset: t, lag mm, f0, gate, base x | k=2.0 [x y z] | k=2.5 [x y z]' % e)
    for i, t in enumerate(range(t0, t1, 2)):
        print('   %3d %5.1f %.4f %.2f %+5.0f | %s | %s' % (t, -1000 * (S[i, 60] + S[i, 61]), S[i, 60], out_[2.0][1][i], local_disp(np.clip(out_[2.0][2][i], -1, 1))[0], local_disp(out_[2.0][0][i]).round(0), local_disp(out_[2.5][0][i]).round(0)))
```