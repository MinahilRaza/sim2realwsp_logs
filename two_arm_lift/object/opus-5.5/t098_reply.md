HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar, about 2 cm above the handle centre, and presses down. The heavy pot does not slide, so the gripper parks; separately, the hold height is marginal.

The rim-height band works as intended. With band, radius 13 cm and no "open" condition, the ideal gate is on in 99-100% of training-like stall states and 61-67% of target stall states. It is on in 0.0% of target grasped states and 0-2.3% of training grasped states. In the surrogate it keeps most of the approach gain: P(no wedge on either arm) is 0.738 in the target versus 0.618 for E1 alone, and 0.838 in training.

Adding the "open" condition costs about 0.04, because when the policy closes early the gate lets a closed gripper descend onto the rim. The band already protects real grasps, so I'll drop it. Radius 12 cm misses most robot0 stalls, so 13 cm it is.

I'll now build this gate from units on top of E1 (WG2: 4 plane units, an upper and a lower height unit per arm, and an AND unit). I'll verify it against the ideal, check where the 2.3% of training grasped states with the gate on occur, measure side effects on actions and hold commands, and rerun the surrogate. If the build matches and hold-phase actions change little, I'll save it as the first candidate.

```python
RHO_B, ZC_B, ZLO_B, BHI, BLO = 0.13, 0.035, 0.012, 100.0, 250.0
gate_band_spec = make_gate_band(use_open=False)
def build_gate_band(Wbase, L0U, L1U, mu0, mu1, k2=3.0, k4=0.5, gam=3.0, bp=300.0):
    W = {k_: v_.copy() for k_, v_ in Wbase.items()}
    for u in L0U: W['b1'] = W['b1'] + W['W1'][:, u]*mu0[u]; W['W1'][:, u] = 0.0
    for v in L1U: W['b2'] = W['b2'] + W['W2'][:, v]*mu1[v]; W['W2'][:, v] = 0.0
    for r in (0,1):
        units = L0U[6*r:6*r+6]; v = L1U[r]
        ie = np.arange(119)[cs[r][3]]; ig = np.arange(119)[sl('gripper%d_to_handle%d'%(r,r))]
        base_ang = -np.pi/2 if r == 0 else np.pi/2; raws = []
        for ang_deg in P4:                       # inside_k = tanh(bp*(rho - (e-p).u_k))
            a_ = base_ang + np.deg2rad(ang_deg); w = np.zeros(119)
            w[ie[0]] -= np.cos(a_); w[ie[1]] -= np.sin(a_); w[0] += np.cos(a_); w[1] += np.sin(a_)
            raws.append((bp*w, bp*RHO_B))
        w = np.zeros(119); w[ig[2]] = 1.0; raws.append((BHI*w, BHI*ZC_B))       # zc - rel_up = zc + g2h_z
        w = np.zeros(119); w[ig[2]] = -1.0; raws.append((BLO*w, -BLO*ZLO_B))    # rel_up - zlo = -g2h_z - zlo
        for u, (w_, b_) in zip(units, raws): W['W0'][u, :] = w_*s_; W['b0'][u] = w_ @ m_ + b_
        W['W1'][v, :] = 0.0
        for u in units: W['W1'][v, u] = gam
        W['b1'][v] = -5*gam
        W['W2'][:, v] = 0.0; W['W2'][8*r+1, v] = -k2/2; W['W2'][8*r+3, v] = -k4/2
        W['b2'][8*r+1] -= k2/2; W['b2'][8*r+3] -= k4/2
    return W
WG2 = build_gate_band(WV, L0U, L1U, mu0, mu1)
_, _, _, _, h1g, outg = policy_forward(WG2, Ocat); h1g = np.asarray(h1g); outg = np.clip(np.asarray(outg), -1, 1)
for r in (0,1):
    Gb = (h1g[:, L1U[r]] + 1)/2; Gi = gate_band_spec[0](Ocat, r)
    print(f"r{r}: built vs ideal corr {np.corrcoef(Gb, Gi)[0,1]:.3f} mean|diff| {np.mean(np.abs(Gb-Gi)):.4f} frac|diff|>0.3 {np.mean(np.abs(Gb-Gi)>0.3):.4f} on-frac ideal {np.mean(Gi>0.5):.3f} built {np.mean(Gb>0.5):.3f}")
ref_ = gated_out(WV, Ocat, gate_band_spec)
for nm_, m__ in [('t<80', tix < 80), ('t>=100', tix >= 100)]:
    d_ = outg[m__] - ref_[m__]
    print(f"{nm_}: WG2 vs WV+ideal: rms {np.sqrt(np.mean(d_**2)):.4f} p99 {np.percentile(np.abs(d_),99):.3f} mean bias j2 r0/r1 {d_[:,1].mean():.3f}/{d_[:,9].mean():.3f}")
# where are training grasped states with gate on?
Gtr0 = np.stack([gate_band_spec[0](Otr[:, t], 0) for t in range(500)], 1)
gm_ = tr['phases'][:, :, 2].copy(); gm_[:, :60] = False; hit = (Gtr0 > 0.5) & gm_
eps_hit = np.where(hit.any(1))[0]
print('train r0 grasped&gate-on: steps', hit.sum(), 'episodes', eps_hit.tolist(), 'lifted at those steps frac', np.mean(tr['phases'][:, :, 4][hit]), 'their success', tr['success'][eps_hit].tolist())
for nm_, Oarr, D in [('TRAIN hold', Otr, tr), ('TARGET hold', Otg, tg)]:
    Oh_ = hold_states(Oarr, D)
    print(f"{nm_}: up mm/step E1 {np.round(up_cmd(WV, Oh_).mean(0),2)} E1+ideal band {np.round(up_cmd(WV, Oh_, gate_band_spec).mean(0),2)} WG2 {np.round(up_cmd(WG2, Oh_).mean(0),2)}")
for env_, O_ in [('TG', O0_tg), ('TR', O0_tr)]:
    TR_, AC_ = surrogate_pre(WG2, O_, T=61); summarize4(env_+' WG2 built', TR_); summarize2(env_+' WG2 built', TR_, AC_)
```