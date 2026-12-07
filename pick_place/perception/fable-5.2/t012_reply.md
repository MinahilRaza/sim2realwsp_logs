HYPOTHESIS: The target environment adds delta(t) = constant world-frame offset b ≈ (+0.015, +0.015, 0) m plus white noise (3 mm/axis) to the observed carton position; the policy is steered mainly through the milk_to_eef_pos inputs, where the offset appears as R(t)^T·b, so the hand settles with the real carton ~2 cm off-centre along the finger-closing axis and the grasp fails or is delayed.

Run 11 clears the remaining concerns. The linearisation residual is 1.2 mm mean (6 mm max) when the hand is within 8 cm of an ungrasped carton and 0.5 mm mean (3.1 mm max) while holding; 917 of the 1017 states above 5 mm come after the task is already solved. Input clipping is negligible (max normalised value 7 against a clip of 10). The 3 mm noise does not shake the hand: high-frequency hand motion is 0.84 mm in target versus 0.89 mm in training, because the policy's own actions already chatter far more (second-difference rms 0.7) than the noise adds (0.05). At unit level the offset shifts first-layer pre-activations by rms 0.15 (up to 0.53 in units 164, 255, 246, 46, 194), spread over many units (top 50 carry 64%), and the edit brings this to 0.006, so a first-layer input correction is the right place rather than a few units. Before saving I will finish the comparison with a hidden-layer mean-shift alternative (b1) and test tolerance to a mis-estimated offset (scale and direction errors); then save candidate (d) and re-verify from the saved tensors.

```python
# alternative (h): cancel the mean hidden-layer shift downstream at b1 (uses mean over pre-grasp + grasped states)
Wb1 = {n: W_orig[n].copy() for n in NAMES}
Wb1['b1'] = Wb1['b1'] - W_orig['W1'] @ (h0_corr - h0_clean)[flat(pre) | flat(grasped)].mean(0)
cands['(h) hidden mean-shift at b1'] = Wb1
print('CHECK 1 / CHECK 2 summary (rms joint-action error | gripper sign-flip fraction), near pre-grasp and grasped states')
for nm, Wn in cands.items():
    r1 = report(Wn, Oc, a_clean, sets); r2 = report(Wn, OG, a_ref_tg, sets_g)
    print(f'{nm:42s} train-states: near {r1["near pre-grasp"][0]:.3f}|{r1["near pre-grasp"][3]:.4f} grasped {r1["grasped"][0]:.3f}|{r1["grasped"][3]:.4f}   target-states: near {r2["near pre-grasp"][0]:.3f}|{r2["near pre-grasp"][3]:.4f} grasped {r2["grasped"][0]:.3f}|{r2["grasped"][3]:.4f}')

# behaviour in the TRAINING environment (clean observations): how far does each candidate move the actions there?
print('\neffect in the training environment (clean obs): rms joint-action change vs original, near pre-grasp / grasped')
for nm, Wn in cands.items():
    r = report(Wn, OT, a_clean, sets)
    print(f'{nm:42s} near {r["near pre-grasp"][0]:.3f}  grasped {r["grasped"][0]:.3f}')

# tolerance of candidate (d) to a mis-estimated offset: the true offset is b_w, the edit assumes b_assumed
print('\ntolerance: edit built for an assumed offset, evaluated on states corrupted with the true offset (0.015, 0.015, 0)')
for lab, ba in [('exact', b_w), ('scale 0.8', 0.8 * b_w), ('scale 1.2', 1.2 * b_w), ('+3 mm in x', b_w + [0.003, 0, 0]), ('+3 mm in y', b_w + [0, 0.003, 0]),
                ('+3 mm in z', b_w + [0, 0, 0.003]), ('fitted (0.0151,0.0148,-0.0002)', np.array([0.0151, 0.0148, -0.0002])), ('none', 0 * b_w)]:
    lam_a = np.array([-np.trace(quad_forms(ba)[k] @ (dq.T @ dq)) / np.trace(dq.T @ dq) for k in range(3)])
    Wa = build_input_fix(np.asarray(ba, float), 'taylor', q0=q0, lam=lam_a)
    r1 = report(Wa, Oc, a_clean, sets)
    print(f'   assumed {lab:32s} rms joint-action error near pre-grasp {r1["near pre-grasp"][0]:.3f}, grasped {r1["grasped"][0]:.3f}, gripper flips near {r1["near pre-grasp"][3]:.4f}')
lam_full = np.array([-np.trace(Mq[k] @ (dq.T @ dq)) / np.trace(dq.T @ dq) for k in range(3)])
print('\nlambda from full-covariance trace formula:', lam_full, ' (top-3-eigen version used before:', lam, ')')
```