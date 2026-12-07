HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the force-limited handle turn then lags the arm's posture, and the policy, which leans joint 1 toward a posture-dependent target angle, stops pushing at q1 of 0.85-0.9, before the handle reaches the 1.2 rad that releases the latch.

The population estimate is consistent with what was observed and gives me a number to report. With a spread of 0.074 rad for model error, the original weights are expected to release the latch on 59% of the 100 placements, 56% after allowing 5% approach failures; the model expects 9.7 successes on the 20 recorded placements, against 11 observed. Row 1 at 5/3 gives 77%, the saved factor of 2.5 gives 84% (75-90% if the release angle is 1.25 or 1.15 rad), and 3 gives 86%. So going to 3 buys about 2 points, and the hardest placements stay uncertain.

One side effect I may be able to remove cheaply is the fast chatter the stronger row 1 is predicted to cause, most clearly in the training plant's door-open hold. That chatter runs through joint 1's acceleration reading, which has zero mean, so reducing that reading changes only fast dynamics and not steady commands. I will test in the loop model whether scaling the joint 1 acceleration reading by 1/2.5 (so that the acceleration-to-command gain of joint 1 returns to its original value) improves the modes on both plants, and check on recorded states that the mean executed commands are unchanged. If it helps on both plants without changing mean commands, I will add it; if it trades one mode for another, I will leave the saved edit as it is.

```python
def scale_reading(Wd, col, g):
    """the policy reads g * obs[col] instead of obs[col] (about zero), via W0 column and b0"""
    W0o = load_original('W0'); direct = W0o[:, col]
    Wd = {n: Wd[n].copy() for n in NAMES}
    Wd['W0'][:, col] += (g - 1.0) * direct
    Wd['b0'] += (g - 1.0) * direct * NORM['obs_mean'][col] / np.sqrt(NORM['obs_var'][col] + NORM['epsilon'])
    return Wd

acc1 = int(np.arange(64)[OBS_FIELDS['joint_acc']][1]); vel1 = int(np.arange(64)[OBS_FIELDS['joint_vel']][1])
print("joint 1 acceleration obs index", acc1, " normalisation mean", NORM['obs_mean'][acc1].round(4), " sd", np.sqrt(NORM['obs_var'][acc1]).round(3),
      "| recorded target sd", obs_t[..., acc1].std().round(3), " train sd", tr['obs'][..., acc1].std().round(3), " clip_obs", NORM['clip_obs'])
F = {'original': W_orig, 'E1 (saved)': E1,
     'F1 = E1 + acc1 x0.4': scale_reading(E1, acc1, 0.4),
     'F2 = E1 + acc1 x0.4 + vel1 x0.65': scale_reading(scale_reading(E1, acc1, 0.4), vel1, 0.65),
     'F3 = row1 x3 + wrist + acc1 x0.333': scale_reading(make_edit4(rows_scale={1: 3.0}, vel_scale={4: 0.65, 6: 0.65}), acc1, 1 / 3)}
SETS_T = {'approach': sub(S_app_tg), 'near': sub(S_near_tg), 'turn': sub(S_turn_tg), 'late': sub(S_late), 'hold': sub(S_hold_tg)}
SETS_R = {'approach': sub(S_app_tr), 'turn': sub(S_turn_tr), 'hold': sub(S_hold_tr)}
for label, SS, plants in (("TARGET-state sets", SETS_T, [(30, 2), (35, 2), (40, 2), (30, 3)]), ("TRAIN-state sets", SETS_R, [(50, 0)])):
    for kp_, dl_ in plants:
        PLx = plant_consts(float(kp_))
        print(f"\n{label}, plant kp={kp_}, delay={dl_}:  fast/slow/chatter unstable fractions (worst 90th-pct root)")
        for nm_, Wd_ in F.items():
            s_ = f"  {nm_:36s}"
            for sn_, S_ in SS.items():
                fv, fp, fc, w90 = frac_unstable(Wd_, S_, PLx, dl_)
                s_ += f" | {sn_}: {fv:.2f}/{fp:.2f}/{fc:.2f} ({w90:.2f})"
            print(s_)
```