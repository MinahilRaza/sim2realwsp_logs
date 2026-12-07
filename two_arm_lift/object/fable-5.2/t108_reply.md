HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold; a residual weak bin (robot1, yaw ≥ 40°) comes from the wider body under its outer finger.

The idealised drive-matched delay gives no gain: robot1 stays at 0.775 on fresh target starts (saved edit 0.772) and training drops to 0.723, so the positive-yaw loss is not a matter of cancelling a larger drive. A much stronger fixed delay (3.0) would raise robot1 on target to 0.827 but cut training's robot1 share from 0.905 to 0.682; the extra delay robot1 would like depends on pot size, which a fixed output-direction edit cannot express, so I keep the plateau value. That closes the design: the saved edit stands. What remains is the final verification of exactly the saved weights, loaded from disk, on all recorded situations. I will run the hold-height report, the per-phase audit and the lift-onset check for them, and list for each of the 20 recorded target episodes whether the predictor gives a clean touchdown for both robots under the original and under the saved edit. I expect the recorded failures that stalled to turn mostly clean, the hold set point about 2.5 cm higher in the target, and training's non-shoulder actions unchanged during the approach.

```python
import numpy as np
W_fin = current_weights()                      # exactly what is saved in /work/edited
W_fin = {k: np.asarray(v, dtype=float) for k, v in W_fin.items()}
print('loaded saved weights; max diff to W_SUBMIT:', max(float(np.abs(W_fin[k] - W_SUBMIT[k]).max()) for k in W_fin))
# (1) recorded target episodes: predictor verdict under original vs saved edit
RS = eval_cand('saved edit', W_fin, show=True)
O0 = CMP['orig']['TARGET']
print('seed yaw   recorded | orig: r0 r1 clean | saved edit: r0 r1 clean (touch step r0/r1)')
n_fail_fixed = 0; n_fail = 0; n_succ_kept = 0; n_succ = 0
for k_, s_ in enumerate(np.asarray(seeds_).astype(int)):
    c0o, c1o = O0['clean'][0][s_], O0['clean'][1][s_]; c0e, c1e = RS['TARGET']['clean'][0][s_], RS['TARGET']['clean'][1][s_]
    t0e, t1e = RS['TARGET']['td'][0]['t'][s_], RS['TARGET']['td'][1]['t'][s_]
    if suc_[k_]: n_succ += 1; n_succ_kept += int(c0e and c1e)
    else: n_fail += 1; n_fail_fixed += int(c0e and c1e)
    print(f'  {s_:3d} {yy[s_]:+6.1f} {"success" if suc_[k_] else "FAILURE"} | {int(c0o)} {int(c1o)} | {int(c0e)} {int(c1e)} ({t0e}/{t1e})')
print(f'recorded failures with both touchdowns clean under the saved edit: {n_fail_fixed} of {n_fail} | recorded successes: {n_succ_kept} of {n_succ}')
tg_idx = np.asarray(seeds_).astype(int)
print('on the 20 recorded starts: orig r0 %.2f r1 %.2f both %.2f | saved edit r0 %.2f r1 %.2f both %.2f' % (
    O0['clean'][0][tg_idx].mean(), O0['clean'][1][tg_idx].mean(), (O0['clean'][0] & O0['clean'][1])[tg_idx].mean(),
    RS['TARGET']['clean'][0][tg_idx].mean(), RS['TARGET']['clean'][1][tg_idx].mean(), (RS['TARGET']['clean'][0] & RS['TARGET']['clean'][1])[tg_idx].mean()))
# (2) hold height regulation
WLf = [('orig', W_orig), ('B', W_B), ('saved', W_fin)]
hold_report('TRAIN hold', Xh_tr[::7], WLf)
hold_report('TARGET hold', Xh_tg[::2], WLf)
# (3) audit by phase and lift onset
audit('TRAIN ', obs_trA, masks_for(ph_tr_))
audit('TARGET', obs_tgA, masks_for(ph_tg_))
for lab_, X_ in (('TRAIN  first 5 steps after both grasped', Xon_tr), ('TARGET first 5 steps after both grasped', Xon_tg)):
    line = f'{lab_} n={len(X_)}: '
    for nm_, Wx_ in WLf:
        i0_, i1_, g0__, g1__ = intended(Wx_, X_.astype(np.float32))
        line += f'| {nm_} dz r0 {np.median(i0_[..., 2]) * 1000:+.1f} r1 {np.median(i1_[..., 2]) * 1000:+.1f} grip closed {np.mean(g0__ > 0):.2f}/{np.mean(g1__ > 0):.2f} '
    print(line)
```