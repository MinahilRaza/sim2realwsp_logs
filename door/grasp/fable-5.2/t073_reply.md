HYPOTHESIS: The policy relies on finger force to finish opening while its fingertip is already touching the handle; the target gripper is too weak for that, so finger 0 stalls under the arm's forward push while the policy, reading finger 1 as open, keeps pushing, and later it under-commands the pull because the hold reading looks like an empty gripper.

The candidate passes the gating checks. The relay fires only in the lag episodes during entry or early turn (target episodes 5, 6, 7, 9, 14, 16, 18, 19) and never in approach, pull or hold. The pinned-finger detector fires only in pinned states and never without the lag detector. The hold pull gain is intact (target 87.7 to 112.7, training 98.6 to 107.9). The cost of three repurposed units is a mean action deviation of 0.023-0.029 (max 0.15) from the re-read-only policy when all gates are off, which is small against action norms of 1-2 but larger than with one unit. Now I repeat the rough free-space extrapolation for this candidate on the frictional cases. The earlier closed-gripper reactions came back to contact depth 15-20 mm toward the handle base; this one should come back with sideways and along-handle offsets inside the entry window. I also check that the constant joint map behind the depth-only direction holds across episodes with different door placements, by comparing its predicted gripper-frame motion with the recorded motion episode by episode.

```python
cases = [('tg5', 5, 47, True), ('tg14', 14, 52, True), ('tg6', 6, 43, True), ('tg16', 16, 40, True), ('tg18', 18, 42, True), ('tr11', None, 54, True)]
for nm_, e, t0, fr in cases:
    if nm_ == 'tr11':
        o0 = Otr[11, t0].astype(float); dq0 = (Otr[11, t0, 14:21] - Otr[11, t0 - 1, 14:21]).astype(float)
    else:
        o0 = Otg[e, t0].astype(float); dq0 = (Otg[e, t0, 14:21] - Otg[e, t0 - 1, 14:21]).astype(float)
    print('\n%s start t=%d hl(mm) %s f0 %.3f f1 %.3f' % (nm_, t0, (1000 * h_local(o0[None], SLQ)[0]).round(1), o0[60], o0[61]))
    for lab, Wd in [('2.5cm closed-response', WG), ('4cm closed-response', Wnew), ('Q depth relief', WQ)]:
        trj = surrogate(o0, dq0, Wd, T=60, frictional=fr)
        summarize(trj, lab)
        if lab.startswith('Q'):
            tr_ = np.array([r[:10] for r in trj], dtype=float)
            print('      Q trajectory (step: x y z f0 | cmd x y z a7): ' + ' ; '.join('%d: %.0f %.0f %.0f %.3f | %+.0f %+.0f %+.0f %+.1f' % (r[0], r[1], r[2], r[3], r[4], r[6], r[7], r[8], r[9]) for r in tr_[[0, 2, 4, 6, 8, 10, 12, 15, 18, 22]]))
# validity of the constant joint map across episodes: predicted vs recorded gripper-frame motion over 6-step windows in the entry phase (t 25..50)
errx = []; mag = []; cosd = []
for O, HL in [(Otr, HLt), (Otg, HLg)]:
    for e in range(O.shape[0]):
        P = []; Aa = []
        for t in range(22, 46, 3):
            dq = O[e, t + 6, 14:21] - O[e, t, 14:21]
            P.append(dq @ J); Aa.append(HL[e, t + 6] - HL[e, t])
        P = np.array(P); Aa = np.array(Aa)
        errx.append(np.abs(P[:, 0] - Aa[:, 0]).mean()); mag.append(np.linalg.norm(Aa, axis=1).mean())
        cosd.append(np.mean(np.sum(P * Aa, 1) / (np.linalg.norm(P, axis=1) * np.linalg.norm(Aa, axis=1) + 1e-9)))
errx = np.array(errx); mag = np.array(mag); cosd = np.array(cosd)
print('\nconstant joint map over 120 episodes (6-step windows, entry approach): mean recorded motion %.1f mm ; depth error mean %.1f mm, worst episode %.1f mm ; direction cosine mean %.3f, min %.3f, 5th pct %.3f' % (1000 * mag.mean(), 1000 * errx.mean(), 1000 * errx.max(), cosd.mean(), cosd.min(), np.quantile(cosd, .05)))
```