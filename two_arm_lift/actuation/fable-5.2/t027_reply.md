HYPOTHESIS: Robot0's joint controller has about half its damping in the target environment; the policy keeps the two arms in step by issuing commands at or beyond the clip limit and relying on the damping-limited speed, so a faster robot0 gets ahead of robot1, strikes its handle while its descent command is still saturated, lifts its side faster and oscillates in the hold.

The second version is saved and verified: joint 1 now has a pace of 1.03 in the reach, and over all joints the pace is 1.06, 1.08, 1.16 and 0.98 across the four phases, against 1.79 everywhere without an edit. On a failed target episode (seed 9) the joint-1 command on the recorded states drops from 1.00 to 0.3-0.5 while the arm is running at 0.29 rad/s, and gripper commands are essentially unchanged. One part of the edit still needs scrutiny: the scale of 0.856 on robot0's arm rows also lowers the static torque for any command inside the clip range by 14%. In the hold phase the load-bearing joints 2 and 3 sit at commands of about 0.9-1.1, close to the limit, so the arm is holding the pot with little torque to spare and a lower static gain could let robot0's side sag until the policy raises its command. I will measure how stiffly the policy reacts in the hold: the within-episode relation between the commands of joints 1, 2, 3 and 5 and their own joint angles and the pot height, the share of hold steps at or over the limit, and the mean executed command in training and in successful target holds. If the policy's command rises by the needed 0.15 within a few millimetres of sag, the scale is harmless; if the reaction is weak, I should keep the static gain at 1 for the load-bearing joints and get the same speed behaviour from a larger velocity term instead.

```python
# hold-phase behaviour of the load-bearing joints in training successes
succ_tr = tr['success'].astype(bool)
R_tr3 = raw_tr.reshape(100, 500, 16); Q0 = tr['obs'][:, :, 19:26]; PZ = tr['obs'][:, :, 2]; H0Z = tr['obs'][:, :, 9]
hold_sl = slice(200, 500)
print('training successes, steps 200-500: per joint mean executed cmd | share |raw|>=1 | share raw>=1.17 | raw percentiles 10/50/90')
for j in range(7):
    r = R_tr3[succ_tr][:, hold_sl, j]
    print('  joint %d: mean executed %+.2f | %.2f | %.2f | %s' % (j, np.clip(r, -1, 1).mean(), (np.abs(r) >= 1).mean(), (r >= 1.17).mean(), np.round(np.percentile(r, [10, 50, 90]), 2)))

# within-episode slopes in the hold: raw_j against own joint angle, and against handle0 height (descriptive, per episode, median over episodes)
def within_slopes(yv, xv):
    sl = []
    for i in np.where(succ_tr)[0]:
        x = xv[i, hold_sl]; y = yv[i, hold_sl]
        if x.std() < 1e-5: continue
        sl.append(np.polyfit(x, y, 1)[0])
    return np.array(sl)
print('within-episode slope of raw_j on own joint angle (per rad) and on handle0 height (per cm), hold phase: median (25-75%)')
for j in [1, 2, 3, 5]:
    s1 = within_slopes(R_tr3[:, :, j], Q0[:, :, j]); s2 = within_slopes(R_tr3[:, :, j], H0Z * 100)
    print('  joint %d: vs own angle %.1f (%.1f..%.1f) | vs handle0 height %.2f (%.2f..%.2f) | joint angle std within hold %.4f rad, handle0 height std %.2f cm' % (
        j, np.median(s1), *np.percentile(s1, [25, 75]), np.median(s2), *np.percentile(s2, [25, 75]), np.median(Q0[succ_tr][:, hold_sl, j].std(1)), np.median(H0Z[succ_tr][:, hold_sl].std(1)) * 100))

# consistent perturbation available without kinematics: raise/lower the whole pot in the observation (pot, handles, gripper-to-handle)
mh = (T_tr >= 200) & np.repeat(succ_tr, 500)
Oh = O_tr[mh][::20]
d_up = (raw_out(W_orig, shift_pot_z(Oh, 0.005))[0] - raw_out(W_orig, shift_pot_z(Oh, -0.005))[0]) / 1.0   # per cm
print('hold states: d raw / d pot height (per cm), robot0 joints 0-6:', np.round(d_up[:, :7].mean(0), 2), ' robot1 joints:', np.round(d_up[:, 8:15].mean(0), 2))
# perturb only gripper0->handle0 z (handle lower relative to the grip site = pot slipping/sagging relative to the hand)
def shift_g0z(O, dz):
    O2 = O.copy(); O2[:, 15] += dz; return O2
d_g = (raw_out(W_orig, shift_g0z(Oh, 0.005))[0] - raw_out(W_orig, shift_g0z(Oh, -0.005))[0])
print('hold states: d raw / d (handle0 - grip0) z (per cm), robot0 joints 0-6:', np.round(d_g[:, :7].mean(0), 2))

# time course of the hold: pot bottom height above the table (pot z - 0.87 + lift threshold reference) in training vs target successes
print('pot centre rise (cm) at steps 150/250/350/450/499: train succ %s | target succ %s' % (
    np.round(np.median(PZ[succ_tr][:, [150, 250, 350, 450, 499]] - 0.87, 0) * 100, 1), np.round(np.median(tg['obs'][succ_t][:, [150, 250, 350, 450, 499], 2] - 0.87, 0) * 100, 1)))
print('pot centre rise at the last step, train successes: min %.1f cm, 10th pct %.1f, median %.1f ; success threshold on pot bottom is 10 cm' % (
    (PZ[succ_tr][:, -1] - 0.87).min() * 100, np.percentile(PZ[succ_tr][:, -1] - 0.87, 10) * 100, np.median(PZ[succ_tr][:, -1] - 0.87) * 100))
```