HYPOTHESIS: The target pot is about 20% larger and heavier. Its centre is 1.4 cm higher, its handles sit 1.4 cm higher above the centre and 1.4 cm further out, and its rim is correspondingly raised. Starting lower and further inward relative to the bar, the policy's approach lands the open fingers on the rim about 5 cm inside the bar and presses down. The heavy pot does not slide, so the gripper stays parked; the policy has no learned rim-clearance behaviour.

The surrogate shows that a 5-plane polygon version of the "over the pot" test works as well as the exact radius gate. In the target, P(no wedge on either arm) is 0.72-0.75 versus 0.62 without the gate, and in training 0.84 versus 0.78. Dropping the "gripper open" condition performs equally or better and saves one unit per arm. One correction: a radius tied to pot height would grow when the pot is lifted, and without the open condition that would fire the gate during the hold. I'll instead use the lift-invariant handle-minus-pot height: radius = (handle_z - pot_z) + 6 cm, which gives 13.4 cm in the target and 12.0 cm in training.

I'll now build it as an explicit, gated override on top of E1:
- **Layer 0:** per arm, 5 plane units plus 1 "low relative to bar" unit, chosen as the units whose replacement by their mean changes the actions least (linearized output effect).
- **Layer 1:** 1 AND unit per arm.
- **Output:** the AND unit subtracts 3 from the shoulder (j2) and 0.5 from the elbow (j4) pre-activations.

The check is that the built gate reproduces the ideal gate on all recorded states (high agreement, small max error). The mean-replaced units should also change the original actions by only a few hundredths, both in approach and in hold. Large deviations on either check would mean I must choose different units or gains.

```python
k2g, k4g, zcg, gam, bz, bp, RHO_OFF = 3.0, 0.5, 0.035, 3.0, 100.0, 300.0, 0.06
clipo = float(NORM['clip_obs']) if 'clip_obs' in NORM else 10.0
# ideal reference gate (raw obs)
def gate_ideal(O, r):
    e = O[:, cs[r][3]]; p = O[:, 0:3]; d = (e - p)[:, :2]; hz = O[:, sl('handle%d_xpos'%r)][:, 2]
    rho_ = (hz - p[:, 2]) + RHO_OFF
    base_ang = -np.pi/2 if r == 0 else np.pi/2; angs = base_ang + np.deg2rad(np.array(P5))
    U = np.stack([np.cos(angs), np.sin(angs)], 1)
    inside = np.all(d @ U.T < rho_[:, None], axis=1)
    rel_up = -O[:, sl('gripper%d_to_handle%d'%(r,r))][:, 2]
    return np.clip((zcg - rel_up)/0.01 + 0.5, 0, 1) * inside
gate_ideal_spec = (gate_ideal, k2g, k4g)
# ---- unit selection on E1 network
rng_ = np.random.default_rng(0)
Ocat = np.concatenate([Otr.reshape(-1,119), Otg.reshape(-1,119)])
Osub = Ocat[rng_.choice(len(Ocat), 6000, replace=False)]
_, _, h0v, _, h1v, outv = policy_forward(WV, Osub); h0v = np.asarray(h0v); h1v = np.asarray(h1v); outv = np.asarray(outv)
_, _, h0all, _, h1all, _ = policy_forward(WV, Ocat); mu0 = np.asarray(h0all).mean(0); mu1 = np.asarray(h1all).mean(0)
Dm = (1 - h1v**2); act_mask = (np.abs(outv) < 1).astype(float)
eff_l0 = np.zeros(256)
for u in range(256):
    dpre1 = (mu0[u] - h0v[:, u])[:, None] * WV['W1'][:, u][None, :]
    dout = (dpre1 * Dm) @ WV['W2'].T * act_mask
    eff_l0[u] = np.sqrt(np.mean(dout**2))
eff_l1 = np.array([np.sqrt(np.mean((((mu1[v] - h1v[:, v])[:, None] * WV['W2'][:, v][None, :]) * act_mask)**2)) for v in range(256)])
L0U = [int(u) for u in np.argsort(eff_l0)[:12]]; L1U = [int(v) for v in np.argsort(eff_l1)[:2]]
print('layer0 units', L0U, np.round(eff_l0[L0U], 4), ' median eff', np.median(eff_l0).round(4))
print('layer1 units', L1U, np.round(eff_l1[L1U], 4), ' median eff', np.median(eff_l1).round(4))
def build_gate(Wbase, L0U, L1U, mu0, mu1):
    W = {k_: v_.copy() for k_, v_ in Wbase.items()}
    # remove old roles (mean replacement)
    for u in L0U:
        W['b1'] = W['b1'] + W['W1'][:, u]*mu0[u]; W['W1'][:, u] = 0.0
    for v in L1U:
        W['b2'] = W['b2'] + W['W2'][:, v]*mu1[v]; W['W2'][:, v] = 0.0
    for r in (0,1):
        units = L0U[6*r:6*r+6]; v = L1U[r]
        ie = np.arange(119)[cs[r][3]]; ih = np.arange(119)[sl('handle%d_xpos'%r)]; ig = np.arange(119)[sl('gripper%d_to_handle%d'%(r,r))]
        base_ang = -np.pi/2 if r == 0 else np.pi/2
        raws = []
        for kk, ang_deg in enumerate(P5):
            a_ = base_ang + np.deg2rad(ang_deg); w = np.zeros(119)
            w[ie[0]] += np.cos(a_); w[ie[1]] += np.sin(a_); w[0] -= np.cos(a_); w[1] -= np.sin(a_)
            w[ih[2]] -= 1.0; w[2] += 1.0
            raws.append((bp*w, -bp*RHO_OFF))
        w = np.zeros(119); w[ig[2]] = 1.0; raws.append((bz*w, bz*zcg))
        for u, (w_, b_) in zip(units, raws):
            W['W0'][u, :] = w_*s_; W['b0'][u] = w_ @ m_ + b_
        W['W1'][v, :] = 0.0
        for u in units[:5]: W['W1'][v, u] = -gam
        W['W1'][v, units[5]] = gam; W['b1'][v] = -5*gam
        W['W2'][:, v] = 0.0; W['W2'][8*r+1, v] = -k2g/2; W['W2'][8*r+3, v] = -k4g/2
        W['b2'][8*r+1] -= k2g/2; W['b2'][8*r+3] -= k4g/2
    return W
WG = build_gate(WV, L0U, L1U, mu0, mu1)
# ---- verification: built gate vs ideal, and side effects
_, _, _, _, h1g, outg = policy_forward(WG, Ocat); h1g = np.asarray(h1g); outg = np.clip(np.asarray(outg), -1, 1)
for r in (0,1):
    Gb = (h1g[:, L1U[r]] + 1)/2; Gi = gate_ideal(Ocat, r)
    print(f"r{r}: built vs ideal  corr {np.corrcoef(Gb, Gi)[0,1]:.3f}  mean|diff| {np.mean(np.abs(Gb-Gi)):.4f}  frac|diff|>0.3 {np.mean(np.abs(Gb-Gi)>0.3):.4f}  ideal on frac {np.mean(Gi>0.5):.3f} built on frac {np.mean(Gb>0.5):.3f}")
# side effect of mean replacement: compare WG with ideal-gate applied to WV
ref_ = gated_out(WV, Ocat, gate_ideal_spec)
tix = np.tile(np.arange(500), len(Otr)+len(Otg))
for nm_, m__ in [('t<80', tix < 80), ('t>=100', tix >= 100)]:
    d_ = outg[m__] - ref_[m__]
    print(f"{nm_}: WG vs WV+ideal gate: rms {np.sqrt(np.mean(d_**2)):.4f}  p99 |d| {np.percentile(np.abs(d_), 99):.3f}  per-arm-joint rms {np.round(np.sqrt(np.mean(d_**2, 0)), 3)}")
```