HYPOTHESIS: The policy reads the gripper's state almost entirely from finger 1; with the target's weak fingers, finger 0 (the one that meets and carries the handle) behaves differently from finger 1: on entry it stalls or is pinned against the handle face while finger 1 opens, so the policy thinks the gripper is open and keeps pushing forward, which holds the weak finger by friction; in the pull it is forced fully open while finger 1 closes on nothing, so the policy thinks the grasp is empty and pulls 20-30% less.

The direction check is reassuring. In lag states the edited weights command a depth retreat or hold-back (from about -25 to -35 mm/step of advance to between -7 and +38 of retreat), continued lateral sweep and a shift along the handle, which is the same pattern the base policy itself produces at pre-advance states when both fingers read closed ([+21.8, -21.8, -19.5]); the continued lateral motion also moves the handle toward the gripper centre, which reduces the opening finger 0 needs. So the response is the policy's own "not open yet" behaviour, triggered by the finger it was not watching. I am now ready to assemble the submission in one self-contained block: re-read share 0.29, detector on unit 61 with switch-on at 3.5 mm lag, a 2.5 cm reading reduction, and handle and hinge terms that confine it to the entry. The stated offline check before saving: exactness on symmetric fingers, stuck-state push near or below zero, target hold pull at training level, no detector activity in pull and hold, and small action changes on all other recorded states; if these hold I save W0, b0, W1, b1 and keep a copy.

```python
import os, shutil
# ---------- FINAL BUILD (self-contained from the original weights) ----------
W_orig = {n: load_original(n) for n in NAMES}
LAM_F, UNIT_F, C_F, CENTRE_F, WIDTH_F, BETA_F, GAMMA_F = 0.29, 61, 0.025, 0.0035, 0.00125, 5.0, 30.0
sdv = np.sqrt(NORM['obs_var'] + NORM['epsilon']); mu = NORM['obs_mean']
# Part 1: re-read finger opening: share LAM_F of the finger-1 reading moved to the mirrored finger-0 input (exact when f0 = -f1)
W1p = {k: v.astype(np.float64).copy() for k, v in W_orig.items()}
w61o = W1p['W0'][:, 61].copy()
W1p['W0'][:, 60] = W1p['W0'][:, 60] - LAM_F * w61o * (sdv[60] / sdv[61])
W1p['W0'][:, 61] = (1 - LAM_F) * w61o
W1p['b0'] = W1p['b0'] - LAM_F * w61o * (mu[60] + mu[61]) / sdv[61]
# Part 2: lag detector on first-layer unit UNIT_F
Wf = {k: v.copy() for k, v in W1p.items()}
all_states = np.concatenate([To.reshape(-1, 64), Go.reshape(-1, 64)], 0)
mean_act = policy_forward(W1p, all_states[::5])[2][:, UNIT_F].mean()
Wf['b1'] = Wf['b1'] + W1p['W1'][:, UNIT_F] * mean_act                      # fold the unit's old mean contribution into b1
ref = np.concatenate([ref_entry(To), ref_entry(Go)], 0)                     # entry states: open fingers, handle not turned, near handle
ref2 = ref.copy(); ref2[:, 60] = np.maximum(ref[:, 60] - C_F, 0.0); ref2[:, 61] = np.minimum(ref[:, 61] + C_F, 0.0)
dh0 = (policy_forward(W1p, ref2)[2] - policy_forward(W1p, ref)[2]).mean(0); dh0[UNIT_F] = 0.0
v_resp = W1p['W1'] @ dh0                                                    # the network's own hidden-layer shift when both fingers read C_F less open
Wf['W0'][UNIT_F, :] = 0.0
Wf['W0'][UNIT_F, 60] = -sdv[60] / WIDTH_F; Wf['W0'][UNIT_F, 61] = -sdv[61] / WIDTH_F
Wf['W0'][UNIT_F, 13] = -BETA_F * sdv[13];  Wf['W0'][UNIT_F, 6] = -GAMMA_F * sdv[6]
Wf['b0'][UNIT_F] = -CENTRE_F / WIDTH_F - (mu[60] + mu[61]) / WIDTH_F - BETA_F * mu[13] - GAMMA_F * mu[6]
Wf['W1'][:, UNIT_F] = v_resp / 2; Wf['b1'] = Wf['b1'] + v_resp / 2
Wf = {k: v.astype(W_orig[k].dtype) for k, v in Wf.items()}
print('dtypes', {k: str(v.dtype) for k, v in W_orig.items()}, ' mean_act', round(float(mean_act), 3), ' |v|', round(float(np.linalg.norm(v_resp)), 2), ' ref n', len(ref))
# ---------- CHECKS ----------
gate_f = lambda S: 0.5 * (1 + policy_forward(Wf, S)[2][:, UNIT_F])
Ssym = To.reshape(-1, 64)[::7].copy(); Ssym[:, 61] = -Ssym[:, 60]
print('symmetric fingers: max |d action| part-1 only', np.abs(a_out({k: v.astype(np.float32) for k, v in W1p.items()}, Ssym) - a_out(W_orig, Ssym)).max().round(6), '; full edit', np.abs(a_out(Wf, Ssym) - a_out(W_orig, Ssym)).max().round(4))
Sst = np.concatenate([Go[5, 44:150], Go[14, 48:112], Go[7, 34:100]])
print('stuck-entry push (target ep 5,14,7): base %+.1f -> edit %+.1f mm/step ; a7 %+.2f -> %+.2f' % (1000 * adv_rate(a_out(W_orig, Sst)).mean(), 1000 * adv_rate(a_out(Wf, Sst)).mean(), a_out(W_orig, Sst)[:, 7].mean(), a_out(Wf, Sst)[:, 7].mean()))
for name, O in [('train', To), ('target', Go)]:
    ph = phases(O); S = O.reshape(-1, 64); g = gate_f(S).reshape(O.shape[0], 500)
    a0 = np.clip(a_out(W_orig, S), -1, 1).reshape(O.shape[0], 500, 8); a1 = np.clip(a_out(Wf, S), -1, 1).reshape(O.shape[0], 500, 8)
    print(name, ': episodes with detector > 0.5:', np.where((g > 0.5).any(1))[0].tolist())
    for k, m in ph.items():
        print(f'   {k:20s} detector mean {g[m].mean():.3f} max {g[m].max():.2f} | mean|d arm| {np.abs(a1 - a0)[m][:, :7].mean():.3f} | pull {1000*pull_rate(a0[m]).mean():+6.1f}->{1000*pull_rate(a1[m]).mean():+6.1f} | adv {1000*adv_rate(a0[m]).mean():+6.1f}->{1000*adv_rate(a1[m]).mean():+6.1f} | a7 sign flips {100*np.mean(np.sign(a1[m][:, 7]) != np.sign(a0[m][:, 7])):.1f}%')
# ---------- SAVE ----------
for n in ['W0', 'b0', 'W1', 'b1']:
    save_edit(n, Wf[n])
print('edited tensors:', edited())
chk = current_weights(); print('saved == built:', all(np.array_equal(chk[n], Wf[n]) for n in NAMES), ' W2/b2 untouched:', np.array_equal(chk['W2'], W_orig['W2']) and np.array_equal(chk['b2'], W_orig['b2']))
if os.path.exists('/work/best_1'): shutil.rmtree('/work/best_1')
shutil.copytree('/work/edited', '/work/best_1'); print(os.listdir('/work/best_1'))
```