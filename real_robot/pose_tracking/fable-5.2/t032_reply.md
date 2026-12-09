HYPOTHESIS: Two causes: (1) the policy's velocity feedback (joint target shifts of up to 0.45 rad per rad/s) has a loop gain well above 1 at the oscillation frequency once the robot's 0.2 s look-ahead at 10 Hz passes fast action changes to the arm, producing the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

The linearisation gives the numbers behind the first cause. The low-frequency position loop is a contraction at all six hold points: the eigenvalues of joint target change per joint position change have magnitude at most 0.76, so position feedback alone cannot oscillate whatever the delay, and it also explains the weak pull toward the goal. The velocity pathway is strong and mostly cross-coupled: the wrist roll target moves 0.24-0.45 rad and the elbow target 0.15-0.29 rad per 1 rad/s of some joint's velocity. At the 4.6 Hz oscillation (29 rad/s) that is a gain of roughly 4-13 before the arm's attenuation, which the training reference generator's acceleration limit caps at a harmless 0.01 rad dither but the robot's look-ahead does not. This suggests the first candidate fix: scale down what the first layer reads from the joint velocity and tip velocity inputs, which leaves the static hold point unchanged because those inputs are zero at rest. Next I will test that candidate at several strengths (velocity columns scaled by 0.5, 0.25, 0.1 and 0) in the pessimistic offline loop for the four goals. I expect the oscillation to shrink with the scale and vanish by about 0.1-0.25; if it persists even at 0, the velocity pathway is not the whole story.

```python
VEL_COLS = np.concatenate([np.r_[fidx(h, 'qd')[:6], fidx(h, 'tv')] for h in range(6)])
def scale_cols(Wd, cols, s):
    W2 = {k: v.copy() for k, v in Wd.items()}; W2['W0'][:, cols] *= s; return W2

def run_set(Wd, ks, T_end=8.0, **kw):
    out = []
    for k in ks:
        lg = sim_target(Wd, **start_from_log(k), T_end=T_end, **kw); m = tail_metrics(lg)
        out.append((k, m))
    return out

ks = [0, 1, 2, 3]
print('Candidate A: W0 columns of arm_qd (6 joints) and tip_vel, all 6 frames, scaled by s. Pessimistic offline loop, last 1 s of 8 s.')
for play_name, play in [('ideal shoulder', (0,)*6), ('sh1 play 0.012', (0, 0.012, 0, 0, 0, 0))]:
    print(f'--- arm variant: {play_name}')
    for s in [1.0, 0.5, 0.25, 0.1, 0.0]:
        Ws = scale_cols(Wn, VEL_COLS, s); res = run_set(Ws, ks, play=play)
        line = '  '.join(f'g{int(T["goal_id"][k])}: d {m["dmean"]:.3f}/{m["dmax"]:.3f} v {m["vmax"]:.2f} {"OK" if m["ok"] else "--"}{"H" if m["held"] > 0.5 else ""}' for k, m in res)
        print(f's={s:4.2f} | {line}')
```