HYPOTHESIS: The target environment corrupts only the pot-position measurement (constant +0.0098 m world-x bias plus iid ≈3 mm per-axis noise in pot_pos, handle0/1_xpos, gripper0/1_to_handle); the 1 cm aiming error displaces the grasp points (robot0 blocked above handle0, closing on nothing, or a marginal grasp that slips), lowering success from about 84% to about 77% on the same seeds, while the noise alone is nearly harmless.

Run 11 quantified the size of the problem: if the target set is the first 10 successes and first 10 failures in seed order, the target success rate on seeds 0-43 is 34/44 = 77%, against 37/44 = 84% in training on the same seeds; six seeds flip to failure (5, 7, 12, 28, 37, 43) and three flip to success (14, 20, 42), so outcomes on marginal seeds are sensitive in both directions. The policy's own training failures include the same "robot0 never grasps" mode (seeds 33, 89, 95, 97, 98), so the realistic goal is to return to training-level reliability (~85%), not above it. In the hold phase, successful target episodes look like their training twins (mean pot height 1.019 vs 1.021 m, return 434.4 vs 434.8, action roughness 0.47 vs 0.46), so noise is benign there. Now I compare fundamentally different ways of compensating the bias, with numbers for both environments, using training states as the true states and the measured corruption model (bias + noise) to synthesise target observations: (A) input-side compensation through b0, (B) a constant output offset in b2, (C) compensation at the second layer through b1, (D) partial/over-compensation strengths, and (E) compensating only the top-k first-layer units that read the bias. The metric is the deviation from the intended action (original policy on the clean state): systematic part and rms; for the training environment, the deviation from the original action on clean observations.

```python
rng = np.random.default_rng(1)
Otr = obs_tr.reshape(-1, 119).astype(np.float64)
a_int = policy_act(W, Otr)                                  # intended action on the true state
def corrupt(O, bxv=0.0098, sig=0.003, rng=rng):
    Oc = O.copy(); n = rng.normal(0, sig, size=(O.shape[0], 3))
    for k, cols in enumerate((xcols, ycols, zcols)): Oc[:, cols] += n[:, [k]]
    Oc[:, xcols] += bxv
    return Oc
O_syn = corrupt(Otr)                                        # synthetic target observations (bias + noise)
O_bias = Otr.copy(); O_bias[:, xcols] += 0.0098             # bias only

dpre0 = W['W0'][:, xcols] @ (0.0098 / std[xcols])           # shift of first-layer pre-activations caused by the bias
x_, pre0_c, h0_c, pre1_c, h1_c, out_c = policy_forward(W, Otr)
x_, pre0_b, h0_b, pre1_b, h1_b, out_b = policy_forward(W, O_bias)

cands = {}
cands['orig'] = W
for s in (0.5, 1.0, 1.5):
    cands[f'A b0 s={s}'] = cand(s)
# B: constant output offset = minus mean (unclipped) output shift caused by the bias on training states
WB = {k: v.copy() for k, v in W.items()}; WB['b2'] = W['b2'] - (out_b - out_c).mean(0); cands['B b2 offset'] = WB
# C: second-layer compensation: b1 -= W1 @ mean(h0_biased - h0_clean)
WC = {k: v.copy() for k, v in W.items()}; WC['b1'] = W['b1'] - W['W1'] @ (h0_b - h0_c).mean(0); cands['C b1 offset'] = WC
# E: compensate only the top-k first-layer units ranked by |dpre0|
order = np.argsort(-np.abs(dpre0))
for k in (10, 50, 150):
    WE = {kk: v.copy() for kk, v in W.items()}
    WE['b0'] = W['b0'].copy(); WE['b0'][order[:k]] -= dpre0[order[:k]]; cands[f'E b0 top-{k} units'] = WE

def report(name, Wc):
    a_t = policy_act(Wc, O_syn); a_b = policy_act(Wc, O_bias); a_c = policy_act(Wc, Otr)
    sys_t = np.abs((a_b - a_int)).mean()                    # mean abs error with bias only (systematic part)
    rms_t = np.sqrt(((a_t - a_int) ** 2).mean())            # rms error with bias + noise
    rms_c = np.sqrt(((a_c - a_int) ** 2).mean())            # training env: rms change of the action
    grip_flip_t = (np.sign(a_t[:, [7, 15]]) != np.sign(a_int[:, [7, 15]])).mean() * 100
    grip_flip_c = (np.sign(a_c[:, [7, 15]]) != np.sign(a_int[:, [7, 15]])).mean() * 100
    print('%-22s target: mean|err| bias-only %.4f, rms err bias+noise %.4f, gripper sign flips %.2f%% | train: rms change %.4f, gripper flips %.2f%%' % (
        name, sys_t, rms_t, grip_flip_t, rms_c, grip_flip_c))
for name, Wc in cands.items(): report(name, Wc)
print('noise-only floor: rms', np.sqrt(((an - a0) ** 2).mean()))

# real target observations: deviation from original policy on de-biased real observations
a_ref = policy_act(W, O_deb)
print('\nreal target obs, rms(act_cand(obs) - act_orig(obs - bias)):')
for name, Wc in cands.items():
    print('   %-22s %.4f' % (name, np.sqrt(((policy_act(Wc, O) - a_ref) ** 2).mean())))

# localisation: how concentrated is the bias pathway in the first layer?
print('\n|dpre0| sorted: top 10', np.round(np.abs(dpre0)[order[:10]], 3), ' units', order[:10].tolist())
print('share of sum|dpre0| in top 10/50/150 units:', [round(float(np.abs(dpre0)[order[:k]].sum() / np.abs(dpre0).sum()), 3) for k in (10, 50, 150)])
print('mean |h0 shift| caused by bias (train states): %.4f ; units with mean |shift| > 0.05: %d' % (np.abs(h0_b - h0_c).mean(), (np.abs(h0_b - h0_c).mean(0) > 0.05).sum()))
```