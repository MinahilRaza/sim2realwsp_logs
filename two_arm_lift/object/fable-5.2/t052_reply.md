HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's timed, saturated shoulder descent then lands the open gripper on the rim or bar top before it is horizontally aligned and stalls there, and its absolute hold height leaves a thinner lift margin.

Run 51 rules out the alignment direction as a stall detector: on recorded stalled robots its value ranges from 0.03 to 1.08 and overlaps the grasping robots (-0.55 to 0.66), so I drop it and keep the phase direction as the only lever for the approach. The key unknown for robustness is whether the horizontal steering converges and stays converged while the arm hovers, or whether clean alignment is only a passing moment. If alignment is stable, a stronger delay plus a reliable descent trigger is the robust design. If it is transient, the descent must be timed and x1.0 (hover level zero) is the right choice. I test this directly with the predictor: force both shoulder actions to zero (pure hover) from the 100 target starts and the 100 training starts for 150 steps. For each step I record the share of episodes whose finger pads would clear the handle and rim by more than 4 mm if lowered at that moment. A share that rises to a plateau and stays means convergence; a peak followed by decay means the alignment is transient.

```python
def clear_now(P, r, b):
    """horizontal clearance (signed distance of the two pads to the solid footprint) if the gripper were lowered now; [N,T]"""
    loc, eloc = tips_local(P, r, tip=TIP)
    return solid_sd(loc[..., 0], loc[..., 1], b).min(-1), eloc
ts_show = [0, 5, 10, 15, 20, 25, 30, 40, 50, 70, 100, 150]
HOV = {}
for env, o_init, b in (('TARGET', init_T, 0.084), ('TRAIN', init_R, 0.07)):
    for nm, Wx in (('orig', W_orig), ('B', W_B)):
        if env == 'TRAIN' and nm == 'B': continue
        fn_h = scaled_shoulder(lambda o, Wx=Wx: policy_act(Wx, o.astype(np.float32)), 0.0)
        P, A_ = free_rollout_freeze(fn_h, o_init, 150, b, freeze=False); HOV[(env, nm)] = P
        for r in (0, 1):
            c, eloc = clear_now(P, r, b)
            print(f'{env} {nm:4s} hover r{r}: share clearance>4mm at t={ts_show}: ' + ' '.join(f'{(c[:, t] > 0.004).mean():.2f}' for t in ts_show))
            print(f'      median clearance mm: ' + ' '.join(f'{np.median(c[:, t])*1000:+.0f}' for t in ts_show) + f' | eef height change mm (median) at t=25/50/150: {np.median(P[:, 25, 56+50*r]-P[:, 0, 56+50*r])*1000:+.0f}/{np.median(P[:, 50, 56+50*r]-P[:, 0, 56+50*r])*1000:+.0f}/{np.median(P[:, 150, 56+50*r]-P[:, 0, 56+50*r])*1000:+.0f}')
            sp = np.linalg.norm(P[:, 1:, F[f'robot{r}_eef_pos']][..., :2] - P[:, :-1, F[f'robot{r}_eef_pos']][..., :2], axis=-1) * 1000
            print(f'      median horizontal eef speed mm/step at t={ts_show[1:]}: ' + ' '.join(f'{np.median(sp[:, t-1]):.1f}' for t in ts_show[1:]))
```