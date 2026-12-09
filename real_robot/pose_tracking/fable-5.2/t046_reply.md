HYPOTHESIS: Two causes: (1) the policy's fast frame-to-frame velocity feedback has a loop gain well above 1 once the robot's 0.2 s look-ahead at 10 Hz passes fast action changes to the arm, producing the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

The internal recursion is not a resonance at the oscillation frequency. Its leading eigenvalues are slow, non-oscillating modes of magnitude 0.96-0.98; the oscillating modes have magnitude 0.88 at a period of 8 steps and 0.82-0.83 at 4.4 steps, and the amplification at a 10-step period is only 1.39 (2.99 for steady inputs). The edit leaves these unchanged. So the action history does not explain the plateau in the reduction factor, and my worry in the last step was not confirmed. A simpler explanation is that the plain standard deviation over a 3 s window also counts slow drift of the mean action, which is legitimate position feedback and would dominate once the fast swing is small. Next I will redo the reduction measurement on the fast band only, removing a 15-step moving average from both the recorded and the edited actions, for the same candidates. If the fast-band reduction grows as the velocity pathway is weakened, the margin estimate from the real data improves and the choice of strength can be made on that basis.

```python
def highpass(x, w=15):
    kern = np.ones(w)/w
    return (x - np.apply_along_axis(lambda c: np.convolve(c, kern, mode='same'), 0, x))[w:-w]
def reduction_fast(cands, ks=(1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19)):
    out = {}
    for name, Wv in cands:
        ratios = []
        for k in ks:
            n = min(LT[k], 400); s0 = max(60, n - 150); seq = T['obs'][k, s0:n]
            ratios.append(highpass(T['actions'][k, s0:n, :6].astype(float)).std(0)/highpass(replay_own_history(Wv, seq)[:, :6]).std(0))
        ratios = np.array(ratios); out[name] = ratios
        print(f'  {name:30s} median reduction a0..a5 {np.median(ratios, 0).round(1)}  min {ratios.min(0).round(1)}')
    return out
route = lambda Wd: edit_body_route(Wd, 0.8, 0.8)
print('FAST-BAND reduction of arm action swings on the recorded target oscillation (15 rollouts, goals 1-3), own action history')
RF = reduction_fast([('average x1 + route (F4)', route(edit_vel_average(Wn, 1.0))), ('average x0.5 + route (F2)', route(edit_vel_average(Wn, 0.5))),
                     ('average x0.35 + route', route(edit_vel_average(Wn, 0.35))), ('average x0.25 + route (F3)', route(edit_vel_average(Wn, 0.25))),
                     ('average x0.1 + route', route(edit_vel_average(Wn, 0.1))), ('scale 0.25 + route', edit_combo(Wn, 0.25, 0.8)),
                     ('scale 0.1 + route (F1)', edit_combo(Wn, 0.1, 0.8)), ('scale 0 + route (F0)', edit_combo(Wn, 0.0, 0.8)), ('route only', route(Wn))])
# same measurement on training hold data: how large is the fast action content of the original vs edited there (dither)?
r_o = []; r_e = []
for k in range(1, 12):
    seq = R['obs'][k, 250:400]; r_o.append(highpass(R['actions'][k, 250:400, :6].astype(float)).std(0)); r_e.append(highpass(replay_own_history(WF2, seq)[:, :6]).std(0))
print('training hold data (rollouts 1-11), fast-band action std: original', np.mean(r_o, 0).round(4), ' F2 edited', np.mean(r_e, 0).round(4))
```