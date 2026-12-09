HYPOTHESIS: cause (1) velocity-feedback instability (edit B fixes it); cause (2) the steady-state offset comes from the frozen body: the policy keeps commanding large body pitch/height changes (pitch +1.6, height −0.5 in action units) and holds the arm at an equilibrium that expects that body motion, so 3–7 cm of error remain (goal 0 also saturates wrist roll), even though a −0.27 rad wrist pitch would close goal 0's error

The goal-0 analysis shows the error is closable by the arm alone (least-squares joint step mostly −0.27 rad on wr0; grid search finds configurations within 1.5 cm), but the policy instead saturates wr1 (action 1.24 > 1) and asks for body pitch/lowering that never happens. I now test counterfactually whether the body-command pathway drives this equilibrium: on the recorded final observations of goal-0 and other rollouts I replace the body entries of the action history with values consistent with the frozen body (pitch 0, roll 0, height +1 = 0.52 m, or all zeros) and measure how the arm action changes, projected onto the joint step that would reduce the fingertip error (via the FK Jacobian). Confirmation: the arm action shifts toward the error-reducing direction by a meaningful amount (≥ 0.03 action units ≈ 1–2 cm of fingertip motion); refutation: no systematic shift, in which case I will rely on the err5 gain and look at the saturated wr1 pathway instead.

```python
def tip_shift_from_action_change(obs_row, da):
    q7 = obs_row[OBS_FIELDS['hist5_arm_q_rel']].astype(np.float64) + DEFAULT7
    tip, Jc = FK(q7); dq = da*HALF
    return Jc[:,:6] @ dq
def body_hist_counterfactual(obs_rows, body_vals):
    o = obs_rows.copy()
    for k in range(10):
        s = OBS_FIELDS[f'act_hist{k}']; o[:, s.start+6:s.start+9] = body_vals
    return o
W = current_weights()
print("Effect of replacing body entries in action history, on recorded final observations (last 50 steps)")
for label, data, idxs in [('target', tg, [0,4,8,1,2,3]), ('train', tr, [0,1,2,3,16,40])]:
    for e in idxs:
        L = data['length'][e]; o = data['obs'][e, L-50:L].astype(np.float32)
        base = policy_forward(W, o)[-1][:, :6].mean(0)
        err = o[:, OBS_FIELDS['hist5_err5']].mean(0)/5
        out=[]
        for bv in [(0.0,0.0,1.0), (0.0,0.0,0.0)]:
            cf = policy_forward(W, body_hist_counterfactual(o, np.array(bv,np.float32)))[-1][:, :6].mean(0)
            da = cf - base; dtip = tip_shift_from_action_change(o[-1], da)
            proj = np.dot(dtip, err)/np.linalg.norm(err)   # positive = toward goal
            out.append(f"bv={bv}: da {np.round(da,3)} tip shift {np.round(dtip,3)} along-err {proj:+.3f} m")
        print(f"{label} r{e} g{data['goal_id'][e]} |err|={np.linalg.norm(err):.3f} body act {np.round(data['actions'][e,L-50:L,6:].mean(0),2)}\n   " + "\n   ".join(out))
```