HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's approach is one coordinated motion in which the saturated shoulder descent and the outward steering by the other joints only meet at the handle after the full training descent, so with the bar top 2.8 cm higher the open gripper lands on the rim or bar top before it has moved far enough outward and stalls there.

Run 52 changed my picture of the approach. With the shoulder forced to zero, the pads do not converge to a clean position: the share with more than 4 mm clearance stays at 0.2 to 0.5 in the target and only 0.3 to 0.6 even in the training geometry, and the gripper drifts 2 cm upward. So horizontal alignment is not an independent feedback loop that finishes while hovering. It is coupled to the shoulder travel, which explains why stronger delays do not raise the clean share and why the best strength is a narrow optimum. To design a fix I need the actual geometry of the path, so this run prints the median gripper path relative to its own handle (lateral x, radial y, height z in the pot frame) over time for five cases: recorded training, recorded target successes and failures, the predicted target approach with A+B x1.0, and the pure hover. I expect the training path to descend and move outward together and reach the bar-top height only at the end of the outward motion, and the target failures to hit bar-top height with several centimetres of radial travel left. If instead the radial offset at touchdown matches between training and target failures, the stall has another cause and the timing story is wrong.

```python
def rel_path(P, r, b):
    """eef position relative to own handle site in pot frame (mirrored for robot1): [N,T,3] = (lateral x, radial y (+ = outward), height z)"""
    _, eloc = tips_local(P, r, tip=TIP)
    return eloc - np.array([0.0, b + 0.085, b - 0.01])
def show_path(name, P, b, ts=(0, 5, 10, 15, 20, 25, 30, 35, 40, 50)):
    ts = [t for t in ts if t < P.shape[1]]
    for r in (0, 1):
        rp_ = rel_path(P, r, b); c, _ = clear_now(P, r, b)
        print(f'{name:30s} r{r} (x,y,z) mm & clear-share at t={ts}: ' + ' '.join(f'({np.median(rp_[:, t, 0])*1000:+.0f},{np.median(rp_[:, t, 1])*1000:+.0f},{np.median(rp_[:, t, 2])*1000:+.0f};{(c[:, t] > 0.004).mean():.2f})' for t in ts))
show_path('TRAIN recorded (all)', obs_tr[:, :60].astype(float), 0.07)
show_path('TRAIN recorded (target seeds)', obs_tr[tg['seed'].astype(int), :60].astype(float), 0.07)
show_path('TARGET recorded successes', obs_tg[succ_t, :60].astype(float), 0.084)
show_path('TARGET recorded failures', obs_tg[~succ_t, :60].astype(float), 0.084)
show_path('TARGET pred original (free)', free_rollout_freeze(lambda o: policy_act(W_orig, o.astype(np.float32)), init_T, 55, 0.084, freeze=False)[0], 0.084)
show_path('TARGET pred A+B x1.0 (freeze)', RES['AB1.0']['TARGET']['P'][:, :60], 0.084)
show_path('TRAIN pred A+B x1.0 (freeze)', RES['AB1.0']['TRAIN']['P'][:, :60], 0.07)
show_path('TARGET hover (B)', HOV[('TARGET', 'B')][:, :60], 0.084)
# shoulder travel and other-joint travel home -> t in recorded training approach (median), to see the coordination
for r in (0, 1):
    q_ = obs_tr[:, :41, F[f'robot{r}_joint_pos']].astype(float); dq_ = q_ - q_[:, :1]
    print(f'TRAIN recorded robot{r} joint travel (rad, median) at t=10: {np.round(np.median(dq_[:, 10], 0), 3)}; t=25: {np.round(np.median(dq_[:, 25], 0), 3)}; t=40: {np.round(np.median(dq_[:, 40], 0), 3)}')
    q_ = obs_tg[:, :41, F[f'robot{r}_joint_pos']].astype(float); dq_ = q_ - q_[:, :1]
    print(f'TARGET recorded robot{r} joint travel (rad, median) at t=10: {np.round(np.median(dq_[:, 10], 0), 3)}; t=25: {np.round(np.median(dq_[:, 25], 0), 3)}; t=40: {np.round(np.median(dq_[:, 40], 0), 3)}')
```