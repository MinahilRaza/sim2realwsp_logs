HYPOTHESIS: cause (1) velocity-feedback instability (fixed by edit B); cause (2) the policy's static error feedback near the goal is weak relative to its tendency to hold the current joint configuration (q→target gain ≈ 0.8 of unity vs. tiny err5→action gains), so it settles 3–7 cm from the goal — a property it already had with the body frozen in the sim, worst for the near-full-extension goal 0 where wrist roll also saturates; the body-command pathway is not the driver (counterfactual: no shift toward the goal)

The action-history counterfactual refutes the "body expectation" mechanism: replacing the body commands by frozen-body-consistent values shifts the arm action by ≤ 0.005 m along the error. So the offset is a static-gain problem of the arm policy itself: the DC gain from err5 to the arm outputs is small (≈ 0.01–0.14 per unit of err5 ≈ per 0.2 m error). I now quantify the static loop: for the final observations I compute how the arm action responds to a scaled error (counterfactual err5 × k) and the resulting fingertip displacement along the error via the FK Jacobian, for several k and for both position (q) gain scaling, to see which input pathway re-weighting most efficiently closes the residual while staying moderate. Confirmation: err5 scaling yields a fingertip shift toward the goal that grows with k (e.g. ≥ 1.5 cm at k=2 for goal 0) — then k ≈ 1.5 is a justified "act more strongly on the error" edit; I will also check that the needed direction for goal 0 (wr0 pitch) is what the network produces.

```python
def cf_scale(obs_rows, cols_list, k):
    o = obs_rows.copy()
    for cols in cols_list: o[:, cols] *= k
    return o
e5_all = [np.array(e5_cols[kf]) for kf in range(6)]; q_all=[np.array(q_cols[kf]) for kf in range(6)]
print("counterfactual at final observations: err5 scaled by k -> arm action change and fingertip shift along error")
for label, data, idxs in [('target', tg, [0,4,1,2,3]), ('train', tr, [0,1,2,3,16,28,40])]:
    for e in idxs:
        L = data['length'][e]; o = data['obs'][e, L-50:L].astype(np.float32); base = policy_forward(W,o)[-1][:, :6].mean(0)
        err = o[:, OBS_FIELDS['hist5_err5']].mean(0)/5; en = np.linalg.norm(err)
        res=[]
        for k in [1.5, 2.0, 3.0]:
            cf = policy_forward(W, cf_scale(o, e5_all, k))[-1][:, :6].mean(0); da=cf-base; dtip = tip_shift_from_action_change(o[-1], da)
            res.append(f"k={k}: along-err {np.dot(dtip,err)/en:+.3f} (|dtip| {np.linalg.norm(dtip):.3f}) da_wr0 {da[4]:+.3f} da_wr1 {da[5]:+.3f}")
        # q-gain reduction counterfactual: q_rel columns scaled by 0.9 (moves the 'hold here' anchor)
        cf = policy_forward(W, cf_scale(o, q_all, 0.9))[-1][:, :6].mean(0); da=cf-base; dtip = tip_shift_from_action_change(o[-1], da)
        print(f"{label} r{e} g{data['goal_id'][e]} |err|={en:.3f}: " + " | ".join(res) + f" | q x0.9: along-err {np.dot(dtip,err)/en:+.3f}")
```