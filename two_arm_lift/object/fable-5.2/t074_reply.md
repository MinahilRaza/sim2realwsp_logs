HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out and its body is 2.8 cm wider; the policy's approach is one fixed diagonal motion timed for the training geometry, so it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls (pressing harder than it would in training, because its shoulder command also depends on absolute height); at steep positive yaw robot1's learned grasp spot beside the pot body is additionally blocked by the wider body; and the absolute hold height leaves a thinner lift margin.

Run 73 fixed the final strengths by rule (robot0 3.03; robot1 1.41 from its early drive at negative yaw) and saved the weights, with a copy in /work/best_2. With both yardsticks the final edit gives, in the target, clean first touchdowns of 0.86 / 0.75 (original 0.24 / 0.46) and both arms entered in 0.78 of starts (original 0.29, B alone 0.33). Training stays at 0.75 / 0.88 clean and 0.75 entered (original 0.71 / 0.89 and 0.71). The rescaling alternative is clearly worse: shrinking the shoulder rows to 0.5 or 0.3 gives only 0.37 to 0.38 entered in the target and halves the lifting effort in the hold (robot0 14.2 against 25.6 mm/step, robot1 2.2 against 7.9). One new observation deserves a check: with both handles grasped and the pot still on the table, the original policy in the target has robot0 pushing down (-10 mm/step), which B changes to about -1 and the final edit to -3. This run compares that state class with the training rollouts (original and final weights) and the recorded times from both-grasped to lift-off and to success in each environment. If training shows similar values to B on the target, B restores the training lift initiation; if training is much more positive for robot0, lift initiation in the target may remain slow and I should look at it further.

```python
Xg_tr = obs_tr[M_tr['grasp']]; Xg_tg = obs_tg[M_tg['grasp']]
print(f'both grasped, pot on table: n train {len(Xg_tr)}, n target {len(Xg_tg)}')
for lab, X_ in (('TRAIN ', Xg_tr), ('TARGET', Xg_tg)):
    for nm, Wx in (('orig', W_orig), ('B', W_B), ('FINAL', W_final2)):
        i0, i1, g0_, g1_ = intended(Wx, X_); pc = preclip_of(Wx, X_)
        print(f'  {lab} {nm:5s}: intended dz mm/step r0 {np.median(i0[..., 2])*1000:+.1f} (p25 {np.percentile(i0[..., 2], 25)*1000:+.1f}, p75 {np.percentile(i0[..., 2], 75)*1000:+.1f}) r1 {np.median(i1[..., 2])*1000:+.1f} (p25 {np.percentile(i1[..., 2], 25)*1000:+.1f}, p75 {np.percentile(i1[..., 2], 75)*1000:+.1f}); shoulder pre-clip r0 {np.median(pc[:, 1]):+.2f} r1 {np.median(pc[:, 9]):+.2f}; sum r0+r1 {np.median((i0 + i1)[..., 2])*1000:+.1f}')
def timing(lab, phases, pfs):
    both = phases[:, :, 2].astype(bool) & phases[:, :, 3].astype(bool)
    tb = np.where(both.any(1), both.argmax(1), -1); tl = pfs[:, 4]; ts_ = pfs[:, 5]
    ok = (tb >= 0); okl = ok & (tl >= 0); oks = ok & (ts_ >= 0)
    print(f'{lab}: both grasped ever {ok.mean():.2f} (first at t med {np.median(tb[ok]):.0f}); of those lift {np.mean(tl[ok] >= 0):.2f}, both->lift steps med {np.median((tl - tb)[okl]):.0f} p90 {np.percentile((tl - tb)[okl], 90):.0f}; both->success steps med {np.median((ts_ - tb)[oks]):.0f} p90 {np.percentile((ts_ - tb)[oks], 90):.0f}')
    return tb
tb_tr = timing('TRAIN  recorded', tr['phases'], tr['phase_first_step']); tb_tg = timing('TARGET recorded', tg['phases'], tg['phase_first_step'])
# how much of the 'grasped on table' time is spent waiting in the target, per episode
both_tg = g_tg[:, :, 0] & g_tg[:, :, 1]
for e_ in np.where(both_tg.any(1))[0]:
    print(f'   target seed {int(tg["seed"][e_]):2d} {"S" if succ_t[e_] else "F"}: both grasped first {int(both_tg[e_].argmax())}, lift first {pf_tg[e_, 4]}, success first {pf_tg[e_, 5]}, steps on table while both grasped {int(M_tg["grasp"][e_].sum())}, final pot bottom height cm {(obs_tg[e_, -1, 2] - 0.084 - 0.8)*100:.1f}')
```