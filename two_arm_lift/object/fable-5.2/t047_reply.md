HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's timed, saturated shoulder descent then lands the open gripper on the rim or bar top before it is horizontally aligned and stalls there, and its absolute hold height leaves a thinner lift margin.

Run 46 showed that the shoulder command is saturated only during the approach (pre-clip median about 3.2 for robot0 and 2.0 to 2.4 for robot1). In the hold phase it is finely regulated, with median -0.07, within-episode sd about 0.23 and almost never saturated. So the noisy alignment directions cannot be given much weight, and the high-SNR phase direction stays the main tool. In the recorded target failures the shoulder keeps pushing down throughout (pre-clip median +0.8 to +1.3 after step 90), which confirms the stall and suggests a second useful property of the delay edit: if the phase projection stays high in stalled states, the edited shoulder command there becomes negative and the gripper lifts off the rim instead of pushing. This run identifies exactly which stored direction, reference and gammas define `W_A`, and evaluates the phase projection and the edited shoulder command on the recorded target states, split into stalled failures and successes over time. If the edited command is clearly negative on stalled states and unchanged (within about 0.2) on successful grasp, lift and hold states, the edit has a built-in recovery and is more robust than a pure timer. If the projection is already near zero in stalls, recovery depends entirely on avoiding the stall.

```python
print('gam', gam, '\ngam0', gam0, '\ngam_t', gam_t)
for dn, dv in (('d_n', d_n), ('d_c2', d_c2)):
    for mn, mv in (('mref', mref), ('mref_c2', mref_c2)):
        for gn, gv_ in (('gam', gam), ('gam0', gam0)):
            try:
                Wt_ = edit_shoulder_dir(W_orig, dv, mv, gv_)
                print(dn, mn, gn, 'max diff to W_A: W2', np.abs(Wt_['W2'] - W_A['W2']).max(), 'b2', np.abs(Wt_['b2'] - W_A['b2']).max())
            except Exception as ex:
                print(dn, mn, gn, 'err', ex)
print('W_AB = B then A?', np.abs(W_AB['W2'] - W_A['W2']).max(), np.abs(W_AB['W0'] - W_B['W0']).max())
# phase projection on recorded target states (original h1) and edited shoulder command
H1tg = Hf(obs_tg).reshape(20, 500, 256)
ph_tg_ = tg['phases'].astype(bool); pf_tg = tg['phase_first_step']
print('target phase_first_step (reach0, reach1, grasp0, grasp1, lift, success), success flag, seed:')
for e_ in range(20): print('  ', int(tg['seed'][e_]), int(succ_t[e_]), pf_tg[e_])
```