HYPOTHESIS: Two causes: (1) the policy's fast frame-to-frame velocity feedback has a loop gain well above 1 once the robot's 0.2 s look-ahead at 10 Hz passes fast action changes to the arm, producing the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

The checks give a mixed result on the first criterion and clear passes on the other two. Check 1: on the recorded oscillation, the edited policy's action swings fall by a median factor of 4.1 and 4.3 on a4 and a5 but only 2.7 and 2.8 on a2 and a3, with minima of 1.4-2.9, so my stated criterion of at least 3 on a2-a5 is not met for a2 and a3. Check 2 passes: the frame-to-frame velocity gain drops from about 0.20 to 0.036 (now equal to the steady-velocity gain, so the differencing is gone) and the position loop stays a contraction (maximum eigenvalue 0.59-0.74). Check 3 passes: 0.033, 0.018, 0.009 and 0.008 m for the four goals. The gripper-open weakness is in the original too (0.076 m against 0.062 m edited), so it is not caused by the edit. Because the robot's look-ahead saturates at the recorded amplitude, its gain for small swings is roughly twice as high, so a reduction of about 4 on the dominant wrist loop leaves a margin I estimate at only 1.4-2 from the real data. I will therefore not save this version yet. Next I will measure the same reduction factors for stronger settings (averaging at 0.35 and 0.25, scaling at 0.1 and 0) to see how much margin each buys.

```python
def reduction_table(cands, ks=(1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19)):
    for name, Wv in cands:
        ratios = []
        for k in ks:
            n = min(LT[k], 400); s0 = max(60, n - 150); seq = T['obs'][k, s0:n]
            ratios.append(T['actions'][k, s0:n, :6].std(0)/replay_own_history(Wv, seq)[:, :6].std(0))
        ratios = np.array(ratios)
        print(f'  {name:30s} median reduction a0..a5 {np.median(ratios, 0).round(1)}  min {ratios.min(0).round(1)}')
route = lambda Wd: edit_body_route(Wd, 0.8, 0.8)
t0 = time.time()
print('Reduction of arm action swings on the recorded target oscillation (goals 1-3, 15 rollouts), action history from own outputs')
reduction_table([('average x0.5 + route (F2)', route(edit_vel_average(Wn, 0.5))), ('average x0.35 + route', route(edit_vel_average(Wn, 0.35))),
                 ('average x0.25 + route (F3)', route(edit_vel_average(Wn, 0.25))), ('average x0.1 + route', route(edit_vel_average(Wn, 0.1))),
                 ('scale 0.1 + route (F1)', edit_combo(Wn, 0.1, 0.8)), ('scale 0 + route (F0)', edit_combo(Wn, 0.0, 0.8)),
                 ('average x1 + route (F4)', route(edit_vel_average(Wn, 1.0)))])
print('time %.0f s' % (time.time() - t0))

# what remains at velocity strength 0: which inputs still carry the action swing on the recorded oscillation? (edited F0, freeze groups at tail mean)
WF0 = edit_combo(Wn, 0.0, 0.8)
Gidx = {'q': np.concatenate([fidx(h, 'q') for h in range(6)]), 'err5': np.concatenate([fidx(h, 'err') for h in range(6)]), 'target': np.concatenate([fidx(h, 'tgt') for h in range(6)]),
        'acth': np.arange(150, 240), 'base': np.arange(0, 12)}
acc = {}
for k in [1, 2, 5, 13, 18]:
    n = min(LT[k], 400); seq = T['obs'][k, 150:n].astype(float); mu = seq.mean(0)
    for g, idx in Gidx.items():
        o2 = np.tile(mu, (len(seq), 1)); o2[:, idx] = seq[:, idx]; acc.setdefault(g, []).append(fwd_batch(WF0, o2)[:, :6].std(0))
print('\nWith the velocity pathway at 0 (F0): action std on the recorded oscillation when only one input group varies (mean of 5 rollouts)')
for g, v in acc.items(): print(f'  only {g:7s} {np.mean(v, 0).round(4)}')
```