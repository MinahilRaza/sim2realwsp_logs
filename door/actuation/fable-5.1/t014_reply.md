HYPOTHESIS: The policy reads arm posture (eef quaternions, joint cos/sin) as its task-phase cue; the target's compliant, delayed actuation drifts the posture out of the training range during the handle turn, so posture-driven hidden units switch to the "pulling" pattern and cut joint-1 effort before the latch releases (~1.26 rad).

Attenuating the quaternion input pathway restores a[1] on the stall observations (0.14 → 0.80 at s = 0) but changes training actions noticeably (mean MAE 0.19, up to 0.37 on a[6]), so I need to see where in the task those training changes occur and whether they matter. First, I want to confirm the mechanism on the successful target episodes: do they succeed because their posture drifted less (so a[1] stayed high), or did they succeed despite OOD posture? I will tabulate, per target episode, the posture z-score and mean a[1] in the handle 0.9-1.25 window, the handle angle at latch release, and the duration of that window, and do the same for training episodes for reference.

```python
def ep_stats(O, A, e):
    h = O[e, :, 13]; hinge = O[e, :, 6]
    win = (h > 0.9) & (h < 1.25) & (hinge < 0.08)
    if win.sum() == 0: return None
    jp = O[e, win, 14:21]
    z = (jp.mean(0) - mu_turn) / sd_turn
    rel_t = np.argmax(hinge > 0.08) if (hinge > 0.08).any() else -1
    return dict(n=win.sum(), a1=A[e, win, 1].mean(), a0=A[e, win, 0].mean(), z0=z[0], z1=z[1], z2=z[2], z5=z[5], quat2=O[e, win, 58].mean(), rel_handle=(h[rel_t] if rel_t >= 0 else np.nan), rel_t=rel_t)
ref = (O_tr[:, :, 13] > 0.9) & (O_tr[:, :, 13] < 1.25) & (O_tr[:, :, 6] < 0.08)
mu_turn = O_tr[ref][:, 14:21].mean(0); sd_turn = O_tr[ref][:, 14:21].std(0)
print('TARGET episodes: succ | n steps in window | a1 | a0 | z0 z1 z2 z5 | quat_site[2] | handle at release | t release')
for e in range(20):
    s = ep_stats(O_tg, A_tg, e)
    if s: print(e, int(tg['success'][e]), s['n'], f"{s['a1']:+.2f} {s['a0']:+.2f} | {s['z0']:+.1f} {s['z1']:+.1f} {s['z2']:+.1f} {s['z5']:+.1f} | {s['quat2']:+.3f} | {s['rel_handle']:.2f} {s['rel_t']}")
    else: print(e, int(tg['success'][e]), 'never reached 0.9')
print('TRAIN (first 20)')
for e in range(20):
    s = ep_stats(O_tr, A_tr, e)
    if s: print(e, int(tr['success'][e]), s['n'], f"{s['a1']:+.2f} {s['a0']:+.2f} | {s['z0']:+.1f} {s['z1']:+.1f} {s['z2']:+.1f} {s['z5']:+.1f} | {s['quat2']:+.3f} | {s['rel_handle']:.2f} {s['rel_t']}")
    else: print(e, int(tr['success'][e]), 'never reached 0.9')
```