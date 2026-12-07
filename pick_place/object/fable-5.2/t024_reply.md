HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower); the policy closes its fingers on a timed, velocity-driven schedule with almost no dependence on hand height relative to the carton, so the fingers clamp the gable of the short carton (contact 4.4-5.8 cm above its origin → failure) unless a chance reopen/reclose puts the contact at ≤ 3.9 cm (→ success); the fix is to make the close decision depend on hand height relative to the carton top.

With fingers forced open the policy keeps descending at every height (commanded -10 to -12 mm per step) and wants to close in about two thirds of states, so withholding the close until the hand is lower is compatible with its behaviour; tipped cartons are never recovered in training (0 of 4), so preventing gable pinches costs nothing there; the pre-contact close drive is mostly below +2.2 (95th percentile) while holding is typically +1.8 to +3.2. To calibrate a height gate from the data rather than from a few cases, I need to know how far the hand descends between the start of the final finger closing and the contact, in both environments, and where the final closing started in target successes versus failures.

```python
def final_close_start(obs, act, e):
    r = contact_stats(obs, act, e)
    if r is None: return None
    tc = int(r[0]); o = obs[e]
    # go back from contact to the step where finger opening was last >= 0.036 (start of the closing that led to contact)
    t = tc
    while t > 5 and o[t, 60] < 0.036 and o[t, 60] <= o[t - 1, 60] + 1e-4:
        t -= 1
    return t, tc, o[t, 51] - o[t, 9], o[tc, 51] - o[tc, 9], o[t, 60], o[tc, 60]
print('TARGET: seed succ | t_start t_contact | eef-milk at start, at contact | descent(cm) | steps | q0 start, contact')
D = []
for e in range(20):
    r = final_close_start(obs_tg, act_tg, e)
    print(f' {seeds[e]:2d} {int(tg["success"][e])} | {r[0]:3d} {r[1]:3d} | {r[2]:.3f} {r[3]:.3f} | {(r[2] - r[3]) * 100:.1f} | {r[1] - r[0]} | {r[4]:.3f} {r[5]:.3f}')
    D.append((tg['success'][e], r[2], r[3], r[1] - r[0]))
D = np.array(D, float)
print('target successes: start height mean', D[D[:, 0] > 0, 1].mean().round(3), 'range', D[D[:, 0] > 0, 1].min().round(3), D[D[:, 0] > 0, 1].max().round(3), '| descent mean cm', ((D[D[:, 0] > 0, 1] - D[D[:, 0] > 0, 2]) * 100).mean().round(2))
print('target failures: start height mean', D[D[:, 0] == 0, 1].mean().round(3), 'range', D[D[:, 0] == 0, 1].min().round(3), D[D[:, 0] == 0, 1].max().round(3), '| descent mean cm', ((D[D[:, 0] == 0, 1] - D[D[:, 0] == 0, 2]) * 100).mean().round(2))
T = np.array([final_close_start(obs_tr, act_tr, e) for e in range(100)], float)
print('TRAIN: start height pcts [5,25,50,75,95]', np.percentile(T[:, 2], [5, 25, 50, 75, 95]).round(3), '| contact height pcts', np.percentile(T[:, 3], [5, 25, 50, 75, 95]).round(3), '| descent cm pcts', np.percentile((T[:, 2] - T[:, 3]) * 100, [5, 25, 50, 75, 95]).round(2), '| steps pcts', np.percentile(T[:, 1] - T[:, 0], [5, 50, 95]))
# hand descent speed in aligned pre-contact phase (actual), both envs
for nm, obs_, act_ in [('train', obs_tr, act_tr), ('target', obs_tg, act_tg)]:
    v = []
    for e in range(obs_.shape[0]):
        r = contact_stats(obs_, act_, e)
        if r is None: continue
        tc = int(r[0]); v.append((obs_[e, tc - 10, 51] - obs_[e, tc, 51]) / 10 * 1000)
    print(nm, 'mean descent speed over last 10 steps before contact (mm/step): mean', np.mean(v).round(2), 'pcts [5,50,95]', np.percentile(v, [5, 50, 95]).round(2))
```