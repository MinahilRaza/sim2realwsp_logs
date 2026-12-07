HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles. The policy's approach lands the open fingers on the rim about 5 cm inside the bar and presses down. The heavy pot does not slide, so the gripper parks there; separately, the hold height is marginal because of the larger pot.

The unit-built gate reproduces the ideal gate closely (correlation 0.98/0.99, mean absolute difference about 0.01). Repurposing 12 layer-0 units and 2 layer-1 units does cost something, though. The action change is 0.084 rms during the approach and 0.062 during the hold (p99 0.27/0.20), mainly in robot0's j2 and robot1's j6/j2. That matters only if it shifts behaviour systematically, so I'll check two things. First, the hold-phase Cartesian up command and its mean bias versus E1 with the ideal gate (E1's own gain was +2.9/+4.6 mm/step), using recorded target and training hold states. Second, the surrogate approach metrics for the built network WG versus the ideal-gate reference. If the hold bias is well below E1's gain and the approach metrics match, WG is acceptable; otherwise I'll reduce the number of repurposed units.

```python
def up_cmd(W_, O_, gs_=None):
    a_ = gated_out(W_, O_, gs_) if gs_ is not None else np.clip(np.asarray(policy_act(W_, O_)), -1, 1)
    return np.stack([cart_from_a(O_, a_[:, 8*r:8*r+7], r)[:, 2] for r in (0,1)], 1)*1000   # mm/step target offset
def hold_states(Oarr, D):
    sel_ = []
    for e in range(len(Oarr)):
        ph_ = D['phases'][e]
        for t in range(150, 500, 5):
            if ph_[t, 2] and ph_[t, 3] and ph_[t, 4]: sel_.append(Oarr[e, t])
    return np.stack(sel_)
for nm_, Oarr, D in [('TRAIN hold', Otr, tr), ('TARGET hold', Otg, tg)]:
    Oh_ = hold_states(Oarr, D)
    u_orig = up_cmd(Wo, Oh_); u_E1 = up_cmd(WV, Oh_); u_ref = up_cmd(WV, Oh_, gate_ideal_spec); u_WG = up_cmd(WG, Oh_)
    gate_on = np.stack([gate_ideal(Oh_, r) for r in (0,1)], 1)
    print(f"{nm_} n={len(Oh_)} up mm/step mean: orig {np.round(u_orig.mean(0),2)} E1 {np.round(u_E1.mean(0),2)} E1+ideal {np.round(u_ref.mean(0),2)} WG {np.round(u_WG.mean(0),2)} | WG-ref rms {np.round(np.sqrt(np.mean((u_WG-u_ref)**2,0)),2)} | ideal gate on frac {np.round(gate_on.mean(0),3)}")
for env_, O_ in [('TG', O0_tg), ('TR', O0_tr)]:
    TR_, AC_ = surrogate_pre(WG, O_, T=61)
    summarize4(env_+' WG built', TR_); summarize2(env_+' WG built', TR_, AC_)
    TRr, ACr = surrogate_pre(WV, O_, T=61, gate_spec=gate_ideal_spec)
    summarize4(env_+' E1+ideal poly5', TRr); summarize2(env_+' E1+ideal poly5', TRr, ACr)
```