HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower); the policy closes its fingers on a timed, velocity-driven schedule with almost no dependence on hand height relative to the carton, so on the short carton it clamps the gable; the repair must make the close decision respect the carton top.

On the recorded target episodes the refined gate does what it should: in all ten failures the close commands issued above 4.6 cm are suppressed (final closing steps 8→0, 6→0, 6→0, 5→0, 7→0, 5→0, 7→0, and so on), while the closings that produced the ten successful grasps are kept (7→7, 2→2, 8→8, 7→7, 6→6, 3→3, …). The gate curve is now 2-3% close above 4.5 cm, 50% at 4.0 cm and original at 3.5 cm and below for the target carton; for the training carton it is original at 5.5 cm and below. One caveat: with the gate the gripper would stay fully open while hovering after placement, and forcing the fingers open in recorded after-placement states changes arm actions by about 0.11 on average with a consistent sign on joints 0, 5 and 6. I need to know whether that could move the hovering hand towards the carton, so I will look at how the hover position relates to finger opening across recorded episodes and estimate the hover's position feedback with displaced states.

```python
# hover analysis: last 100 steps of successful episodes
def hover_table(obs, succ, name):
    rows = []
    for e in np.where(succ > 0)[0]:
        o = obs[e, 400:500]
        rows.append([o[:, 60].mean(), -o[:, 61].mean(), o[:, 49].mean(), o[:, 50].mean(), o[:, 51].mean(), np.linalg.norm(o[:, 49:52] - o[:, 7:10], axis=1).min(), o[:, 51].std()])
    rows = np.array(rows)
    print(name, 'hover (steps 400-499) over successful episodes, n =', len(rows))
    print('   q0 mean pcts [5,25,50,75,95]:', np.percentile(rows[:, 0], [5, 25, 50, 75, 95]).round(4))
    print('   eef xyz mean', rows[:, 2:5].mean(0).round(3), 'std', rows[:, 2:5].std(0).round(3), '| min dist to carton: min', rows[:, 5].min().round(3), 'median', np.median(rows[:, 5]).round(3))
    hi = rows[:, 0] > 0.0392; print('   episodes with fingers essentially fully open (q0>0.0392):', hi.sum(), '| their eef xyz mean', rows[hi, 2:5].mean(0).round(3) if hi.sum() else None, '| others', rows[~hi, 2:5].mean(0).round(3))
    print('   corr(q0, eef x,y,z):', [np.corrcoef(rows[:, 0], rows[:, k])[0, 1].round(2) for k in (2, 3, 4)])
    return rows
ht = hover_table(obs_tr, tr['success'], 'TRAIN'); hg = hover_table(obs_tg, tg['success'], 'TARGET')
# position feedback of the hover: commanded cartesian motion vs displacement, original fingers vs forced open
H = np.concatenate([obs_tr[tr['success'] > 0][:, 450:500:10].reshape(-1, 64), obs_tg[tg['success'] > 0][:, 450:500:10].reshape(-1, 64)])
print('hover states n', len(H), ' q0 mean', H[:, 60].mean().round(4))
for label, Xh in [('recorded fingers', H), ('fingers forced open', open_fingers(H))]:
    print(label)
    for ax, nm in [(0, 'x'), (1, 'y'), (2, 'z')]:
        line = f'   displace along {nm}: '
        for dd in [-0.04, -0.02, 0.0, 0.02, 0.04]:
            d = np.zeros(3); d[ax] = dd
            X2, _, _ = displace(Xh, d); o = raw_out(f32(orig), X2.astype(np.float32)); c = cart_cmd(X2, o) * 1000
            line += f'[{dd:+.2f}: cmd {c[:, 0].mean():+5.1f} {c[:, 1].mean():+5.1f} {c[:, 2].mean():+5.1f}] '
        print(line)
```