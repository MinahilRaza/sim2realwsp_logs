HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff, so the hand descends about 3× slower near the carton while the gripper still closes at full speed. The fingers narrow below the carton width while still above it (rel z at 55 mm opening: 9.0 cm target vs 5.6 cm train), and the carton is pushed over.

The peak-based measure gives a clear picture. Closing onsets happen at similar heights (rel z 9.4 vs 9.2 cm), but the target descent speed at onset is -0.054 vs -0.158 cm/step. Target fingers go from 75 to 55 mm in a median 3 steps versus 11 in train: in train the policy usually pauses closing while the hand keeps descending, and in target it closes straight through. Lateral misalignment at onset is also larger (2.2 vs 1.25 cm). Before choosing between "make the arm faster" (output gain) and "make the gripper wait" (input cue / closing drive), I need to know why B (joint outputs ×2) did not speed up the approach in the probe. If the joint actions are already near saturation during the approach, the arm cannot be sped up by gain and the fix must act on the gripper decision. I will also print a7 around onset in matched train/target episodes to see what the train-side pause looks like.

```python
def window_stats(obs, act, cs, n):
    sat, mag, a7pos = [], [], []
    for e in range(n):
        if np.isnan(cs[e, 4]): continue
        t0 = int(cs[e, 4]); s0 = max(t0 - 30, 0)
        A_ = act[e, s0:t0 + 1, :7]
        sat.append(np.mean(np.abs(A_) > 0.98, axis=0)); mag.append(np.mean(np.abs(A_), axis=0))
        a7pos.append(np.mean(act[e, t0:t0 + 15, 7] > 0))
    return np.mean(sat, 0), np.mean(mag, 0), np.mean(a7pos)
for nm_, ob, ac, cs, n in [('train', obs_tr, act_tr, c2_tr, 100), ('target', obs_tg, act_tg, c2_tg, 20)]:
    s_, m_, p_ = window_stats(ob, ac, cs, n)
    print(nm_, 'sat frac per joint (30 steps before onset):', np.round(s_, 2), ' mean|a|:', np.round(m_, 2), ' frac a7>0 in 15 steps after onset %.2f' % p_)
for e in [9, 12, 13, 19]:
    for nm_, ob, ac, cs in [('tr', obs_tr, act_tr, c2_tr), ('tg', obs_tg, act_tg, c2_tg)]:
        t0 = int(cs[e, 4]); ts = np.arange(t0 - 4, t0 + 16, 2)
        op = opening(ob[e]); relz = (ob[e, :, 51] - ob[e, :, 9]) * 100
        print(nm_, e, 'a7:', np.round(ac[e, ts, 7], 2))
        print('      open:', np.round(op[ts], 0), ' relz:', np.round(relz[ts], 1))
```