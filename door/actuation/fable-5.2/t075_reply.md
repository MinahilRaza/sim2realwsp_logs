HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the force-limited handle turn then lags the arm's posture, and the policy, which leans joint 1 toward a posture-dependent target angle, stops pushing at q1 of 0.85-0.9, before the handle reaches the 1.2 rad that releases the latch.

Reducing joint 1's acceleration reading by the inverse of the row 1 factor removes the stability cost of the stronger row on both plants. At the estimated target plant the fast and slow modes in the approach drop from 8% and 10% to 0% and 0%, and the near approach from 8% to 0%; at stiffness 35 the approach goes from 18% to 3%. On the training plant the predicted problems disappear: the approach fast mode goes from 38% to 0% and the hold chatter from 42% to 0%, below even the original's chatter level. Physically this makes sense: scaling row 1 multiplies every feedback path into joint 1's command, and the acceleration path is the one that cannot tolerate the higher gain; restoring only that path keeps the posture gain raised. Also scaling the velocity reading makes the turn slightly worse, so I leave that out.

With this compensation the stability argument for stopping at 2.5 weakens: the factor of 3 version is also clean at nominal and on the training plant. I will compare factors 2.5, 3, 3.5 and 4, each with the acceleration reading scaled by the inverse factor, on four criteria: loop modes on both plants and at stiffness 35, the two-state prediction of final handle angle, the predicted opening drive in the recorded successes, and the change of mean executed commands on recorded states (which should be negligible for everything except joint 1). I will choose the largest factor that is clean on all four.

```python
def build_F(s):
    return scale_reading(make_edit4(rows_scale={1: s}, vel_scale={4: 0.65, 6: 0.65}), acc1, 1.0 / s)

FS = {s: build_F(s) for s in (2.5, 3.0, 3.5, 4.0)}
print("loop modes: fast/slow/chatter unstable fractions (worst 90th-pct root)")
for label, SS, plants in (("TARGET-state sets", SETS_T, [(30, 2), (35, 2)]), ("TRAIN-state sets", SETS_R, [(50, 0)])):
    for kp_, dl_ in plants:
        PLx = plant_consts(float(kp_)); print(f" {label}, kp={kp_}, delay={dl_}")
        for s, Wd_ in FS.items():
            s_ = f"   row1 x{s:.1f}, acc1 x{1/s:.2f}"
            for sn_, S_ in SS.items():
                fv, fp, fc, w90 = frac_unstable(Wd_, S_, PLx, dl_)
                s_ += f" | {sn_}: {fv:.2f}/{fp:.2f}/{fc:.2f} ({w90:.2f})"
            print(s_)

print("\ntwo-state model, predicted final handle angle for the 7 failing episodes (before the +0.03 mid-turn gain):")
a_s_list = []
for e in fail_specific:
    th0 = handle_at_q1(tg, e, 0.70); th_end = obs_t[e, -1, 13]; prof0 = a1_of_q1(W_orig, e, grid)
    lo_, hi_ = 0.0, 1.0
    for _ in range(40):
        mid_ = 0.5 * (lo_ + hi_)
        if final_theta(prof0, th0, mid_) > th_end: lo_ = mid_
        else: hi_ = mid_
    a_s_list.append(0.5 * (lo_ + hi_))
for s, Wd_ in FS.items():
    fin = [final_theta(a1_of_q1(Wd_, e, grid), handle_at_q1(tg, e, 0.70), a_s) for e, a_s in zip(fail_specific, a_s_list)]
    print(f"   row1 x{s:.1f}: {np.round(fin, 3)}  mean {np.mean(fin):.3f}  min {np.min(fin):.3f}")

print("\nopening phase of the 11 target successes: mean executed a1 and predicted opening drive (original drive first)")
for s, Wd_ in FS.items():
    dr0, dr1, a1m = [], [], []
    for e in succ_list:
        o = obs_t[e]; m_ = (o[:, 6] > 0.08) & (o[:, 6] < 0.3)
        u0 = np.clip(preclip(W_orig, o[m_])[:, :7], -1, 1).mean(0); u1 = np.clip(preclip(Wd_, o[m_])[:, :7], -1, 1).mean(0)
        dr0.append(g_open @ u0); dr1.append(g_open @ u1); a1m.append(u1[1])
    print(f"   row1 x{s:.1f}: a1 {np.mean(a1m):+.2f}  drive {np.mean(dr0):.2f} -> {np.mean(dr1):.2f}  (worst episode change {np.min(np.array(dr1) / np.array(dr0) - 1) * 100:+.1f}%)")

print("\nmean executed-command change vs original on recorded target states, by phase (a0..a7), and a1 saturation:")
O_all = obs_t; flat = O_all.reshape(-1, 64); c0 = np.clip(preclip(W_orig, flat), -1, 1).reshape(20, 500, 8)
for s, Wd_ in FS.items():
    c1 = np.clip(preclip(Wd_, flat), -1, 1).reshape(20, 500, 8)
    print(f"  row1 x{s:.1f}:")
    for k_, m_ in phase_masks(O_all).items():
        d_ = (c1 - c0)[m_]
        print(f"     {k_:26s} {np.round(d_.mean(0), 3)}  | a1 {c0[..., 1][m_].mean():+.2f} -> {c1[..., 1][m_].mean():+.2f}")
```