HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower); the policy closes its fingers on a timed, velocity-driven schedule with no dependence on hand height relative to the carton, so on the short carton it clamps the gable; the fix is a height-aware close gate, and what remains is to make sure the gate does not disturb the arm's positioning, which reacts to finger motion.

The arm reacts to the signed finger velocity: closing fingers (-0.07 m/s) move the hand about (-2, -1, -1.5) mm per step, opening fingers (+0.07) about (+3, +5, +1.4), and still fingers about (+1.6, +1, +1.2) relative to the recorded descent average; the extra motion with still fingers points along the tilted gripper x-axis (horizontal 2.9 mm with 1.3 mm upward), which looks like the approach servo restoring its own alignment target. Whether that is harmful depends on what the approach servo aligns: if it keeps the carton's vertical axis centred between the pads at whatever height the hand is, holding the fingers open during the extra descent is safe; if it holds a fixed gripper-frame offset, the hand would slide off-centre as it descends. I will compute where the carton axis crosses the pad plane (x_pad, y_pad in the gripper frame) at the first close command, across all episodes with their widely varying arrival heights, and at contact.

```python
def pad_offset(o):
    """where the carton's vertical axis crosses the gripper z=0 plane (pad plane), in gripper-frame x,y. Uses current eef pose and milk_pos (not the lagged rel field)."""
    R = Rot.from_quat(o[..., 52:56]); rel = R.inv().apply(o[..., 7:10] - o[..., 49:52]); u = R.inv().apply(np.array([0, 0, 1.0]) * np.ones_like(rel))
    lam = -rel[..., 2] / u[..., 2]
    return rel[..., 0] + lam * u[..., 0], rel[..., 1] + lam * u[..., 1], rel
rows = []
for nm, obs_, act_, fc_, succ in [('train', obs_tr, act_tr, fc_tr, tr['success']), ('target', obs_tg, act_tg, fc_tg, tg['success'])]:
    for e in range(obs_.shape[0]):
        r = contact_stats(obs_, act_, e); tc = int(r[0])
        xa, ya, rela = pad_offset(obs_[e, fc_[e]]); xc, yc, relc = pad_offset(obs_[e, tc - 1])
        rows.append((nm, e, succ[e], obs_[e, fc_[e], 51] - obs_[e, fc_[e], 9], rela[0], rela[2], xa, ya, obs_[e, tc - 1, 51] - obs_[e, tc - 1, 9], relc[0], xc, yc))
df = pd.DataFrame(rows, columns=['env', 'ep', 'succ', 'h_close', 'relx_close', 'relz_close', 'xpad_close', 'ypad_close', 'h_contact', 'relx_contact', 'xpad_contact', 'ypad_contact'])
for nm in ['train', 'target']:
    d = df[df.env == nm]
    print(nm, 'at first close: x_pad mean %.4f std %.4f | y_pad mean %.4f std %.4f | rel_x mean %.4f std %.4f' % (d.xpad_close.mean(), d.xpad_close.std(), d.ypad_close.mean(), d.ypad_close.std(), d.relx_close.mean(), d.relx_close.std()))
    print('    corr(h_close, x_pad_close) %.2f, slope %.3f | corr(h_close, rel_x_close) %.2f, slope %.3f' % (np.corrcoef(d.h_close, d.xpad_close)[0, 1], np.polyfit(d.h_close, d.xpad_close, 1)[0], np.corrcoef(d.h_close, d.relx_close)[0, 1], np.polyfit(d.h_close, d.relx_close, 1)[0]))
    for lo, hi in [(0, 0.05), (0.05, 0.07), (0.07, 0.09), (0.09, 0.2)]:
        m = (d.h_close >= lo) & (d.h_close < hi)
        if m.sum(): print(f'    h_close in [{lo},{hi}): n {m.sum():2d} rel_x {d.relx_close[m].mean():+.4f} x_pad {d.xpad_close[m].mean():+.4f} (std {d.xpad_close[m].std():.4f}) y_pad {d.ypad_close[m].mean():+.4f}')
    print('    at contact-1: x_pad mean %.4f std %.4f | y_pad mean %.4f std %.4f | by success: x_pad %.4f (succ) %.4f (fail), |y_pad| %.4f (succ) %.4f (fail)' % (d.xpad_contact.mean(), d.xpad_contact.std(), d.ypad_contact.mean(), d.ypad_contact.std(), d.xpad_contact[d.succ > 0].mean(), d.xpad_contact[d.succ == 0].mean(), d.ypad_contact[d.succ > 0].abs().mean(), d.ypad_contact[d.succ == 0].abs().mean()))
```