HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold; a residual weak bin (robot1, yaw ≥ 40°) comes from the wider body under its outer finger.

The step-0 close command is a one-step blip that also occurs in 28% of training episodes; fingers are fully open (78 mm median, 76 mm at the 10th percentile) at touchdown under `best_2` in the target, and 99% of touchdowns straddle a bar, against 67% for robot0 with the original. The closing commands follow the delayed descent rather than a clock: under `best_2` in the target robot0's close share rises from 0.01 at step 25 to 0.50 at step 40, tracking its touchdown at step 36. So the sequence is state-driven and survives the delay. For the comparison of alternatives I still need numbers for two candidates I built earlier but did not record: A alone (in `RES`) and the `ALT` weight sets, whose construction I must identify by diffing against the original. I will score them with the same predictor and, for each, also measure the shoulder command during recorded lift and hold states, since my notes say uniform shoulder scaling damages the lift.

```python
import numpy as np
# what are the ALT weight sets?
for k_, Wd_ in ALT.items():
    desc_ = []
    for n_ in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']:
        d_ = Wd_[n_] - W_orig[n_]
        if np.abs(d_).max() > 1e-12:
            if d_.ndim == 2:
                rows_ = sorted(set(np.argwhere(np.abs(d_) > 1e-12)[:, 0].tolist()))
                ratio_ = [float(np.median(Wd_[n_][r_] / W_orig[n_][r_])) for r_ in rows_[:4]]
                desc_.append(f'{n_}: rows {rows_[:6]} (n={len(rows_)}), median ratio to orig {np.round(ratio_, 3)}')
            else:
                idx_ = np.where(np.abs(d_) > 1e-12)[0]
                desc_.append(f'{n_}: idx {idx_[:6].tolist()} (n={len(idx_)}), new/orig {np.round(Wd_[n_][idx_[:4]] / W_orig[n_][idx_[:4]], 3)}')
    print('ALT', k_, '|', ' ; '.join(desc_))
# A alone (no B): rebuild with the same direction and gammas on original weights
W_Aonly2 = edit_shoulder_dir(W_orig, d_B, mref_B, G_FINAL)
ALTS = [('orig', W_orig), ('B only', W_B), ('A only (dir delay, no B)', W_Aonly2), ('ALT 0.5', ALT[0.5]), ('ALT 0.3', ALT[0.3]), ('best_2 = A+B', W_final2)]
RA = {}
for nm_, Wx_ in ALTS:
    RA[nm_] = eval_cand(nm_, Wx_)
# effect on lift / hold shoulder commands and intended vertical motion on recorded states (both envs)
ph_tr_ = trD['phases'].astype(bool); ph_tg_ = tgD['phases'].astype(bool)
def phase_cmd(lab, X, mask):
    Xm = X[mask]
    line = f'{lab} n={len(Xm)}: '
    for nm_, Wx_ in ALTS:
        i0_, i1_, g0__, g1__ = intended(Wx_, Xm.astype(np.float32))
        line += f'| {nm_}: dz mm/step r0 {np.median(i0_[..., 2]) * 1000:+.1f} r1 {np.median(i1_[..., 2]) * 1000:+.1f}, grip closed {np.mean(g0__ > 0):.2f}/{np.mean(g1__ > 0):.2f} '
    print(line)
both_tr = ph_tr_[:, :, 2] & ph_tr_[:, :, 3]; both_tg = ph_tg_[:, :, 2] & ph_tg_[:, :, 3]
phase_cmd('TRAIN  both grasped, not yet lifted', obs_trA, both_tr & ~ph_tr_[:, :, 4])
phase_cmd('TRAIN  lifted, below success      ', obs_trA, both_tr & ph_tr_[:, :, 4] & ~ph_tr_[:, :, 5])
phase_cmd('TARGET both grasped, not yet lifted', obs_tgA, both_tg & ~ph_tg_[:, :, 4])
phase_cmd('TARGET lifted, below success      ', obs_tgA, both_tg & ph_tg_[:, :, 4] & ~ph_tg_[:, :, 5])
```