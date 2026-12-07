HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the pre-closing fingers do not catch the carton during the descent; the hand is therefore not braked at grasp height, runs on until the palm bumps the carton top, and that stop triggers firm close and lift together with the fingers still too wide; the release also finishes ~13 steps late.

The release estimate supports the saved kappa. With the slow gripper the original policy lets go a predicted 13 steps past the training release point and lands the carton at a median x of -0.041 (10th percentile -0.089, edge at -0.095), with 21% within 25 mm of the far edge or beyond. The saved edit brings the landing to x -0.011 (training reference -0.004) with 7% near the far edge and the entry-side share unchanged at 6%; larger kappa (3.0) starts to raise entry-side cases to 10%. The cost is on the training side: with the fast gripper the same advance releases 9 steps early, at the entry edge of the compartment, so together with the early finger closing I expect a clearly lower training-environment success. Both parts are anticipations sized for the slow gripper, and no fixed anticipation can suit both finger speeds. I will now check the tails of the release timing for the saved edit, confirm the saved files load and match, and collect the before/after summary numbers for the report.

```python
We = current_weights()
print('saved tensors:', edited(), '| W2 equal to built:', np.array_equal(load('W2'), W2n), '| b2 equal:', np.array_equal(load('b2'), b2n), '| shapes', load('W2').shape, load('b2').shape)
print('unchanged tensors identical to original:', all(np.array_equal(load(k), load_original(k)) for k in ['W0', 'b0', 'W1', 'b1']))
print('release timing vs training point with the saved edit (slow gripper, n=%d): min %+d, p05 %+.0f, median %+.0f, p95 %+.0f, max %+d ; share earlier than training point by >=2 steps: %.3f'
      % (len(prF), prF.extra.min(), prF.extra.quantile(.05), prF.extra.median(), prF.extra.quantile(.95), prF.extra.max(), (prF.extra <= -2).mean()))
print('predicted landing beyond a compartment edge (centre outside): original far side %.3f / entry side %.3f ; saved edit far side %.3f / entry side %.3f'
      % ((pr0.x_land < -0.095).mean(), ((pr0.x_land > 0.10) | (pr0.y_land < 0.035)).mean(), (prF.x_land < -0.095).mean(), ((prF.x_land > 0.10) | (prF.y_land < 0.035)).mean()))
# flicker check: close commands between the new open command and the predicted release, on target carries (carton still held there in the recording)
for _, r in Rg.iterrows():
    e = int(np.where(tgD['seed'] == r.seed)[0][0]); trv = int(ls_all[(False, int(r.seed))]); to = int(r.t_open); a_new = a7_of(We, tgD, e); tn = to
    for t in range(trv + 6, to + 1):
        if (a_new[t:t+3] < 0).all(): tn = t; break
    win = a_new[tn:tn+20]
    print('  target seed %2d: open cmd step %d -> %d (advance %d); close cmds in the following 20 steps: %d; a7 around new open cmd: %s' % (r.seed, to, tn, to - tn, (win > 0).sum(), np.round(a_new[tn-3:tn+5], 2).tolist()))
# summary table (slow gripper = target model, fast = training model), original vs saved edit
summ = []
for nm_, Wd_ in [('original', W0d), ('saved edit', We)]:
    for gnm, (s_, b_, g_) in [('slow (target)', (S_TG, B_TG, G_TG)), ('fast (training)', (S_TR, B_TR, G_TR))]:
        arr, fl, w15m = arrival_arrays_W(Wd_, s_, b_, g_); karr, depth, clear = arr
        Ws, _, _ = replay(Wd_, trD, eps_v, TMAX, s=s_, beta=b_, gamma=g_, w_floor=None); gap = Ws[np.arange(len(eps_v)), trev_v] - gw_v
        summ.append(dict(policy=nm_, gripper=gnm, gap_at_reversal_mm=np.median(gap), within5mm=(gap <= 5).mean(), arrival_window=good_share(arr, 4, 0.008, 4.0), late=((clear >= 4) & (karr < -4)).mean(),
                         blocked_or_top_edge=((clear < 4) | (depth < 0.008)).mean(), arm_sign_flips=fl))
print(pd.DataFrame(summ).round(3).to_string())
```