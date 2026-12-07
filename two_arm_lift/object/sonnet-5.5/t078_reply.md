HYPOTHESIS: The 1.2x larger target pot puts the handle bar 2.8 cm higher (and 1.4 cm farther out). The policy's early feedforward descent, calibrated for the training bar height, brings the fingers to bar height while still inward, so they land on the bar or rim. Its joint-configuration height set point then keeps pressing them there and later holds the pot 2.8 cm too low.

Run 77 found no dead units. The least important first-layer unit (7) and last-layer unit (150) each change actions by only about 0.007-0.010 on average when replaced by their mean (medians 0.015 / 0.022). Repurposing them for a size-gated drive costs little.

Next I'll construct three candidate weight sets, without saving any yet:
- **A, perception only:** a linear W0/b0 edit making the policy perceive its shoulder and elbow configuration (and eef height) lowered by the extra handle height, 2·(mean handle z - pot z - 0.060).
- **B, drive only:** unit 7 reads the same cue through a soft one-sided gate (zero at the training size, about linear up to the target size, saturating beyond). Unit 150 relays it to an upward joint command per arm, calibrated so the hold height rises by the extra handle height (0.42 / 0.60).
- **C:** A plus 0.75 of B.

The first checks are on recorded states. Training-environment actions should barely change, while target actions change. The predicted hold-height change on held target states should be about +2.8 cm for A and B, and about zero in training.

```python
import copy
SD = np.sqrt(NM['obs_var'] + NM['epsilon']); MU = NM['obs_mean']
CUE_C = {2:-1.0, 9:0.5, 12:0.5}; CUE_0 = -0.060; CUE_T = 0.0135
def edit_perception(W, joints_dq=DQV, nm='up', scale=1.0):
    W = {k: v.copy() for k,v in W.items()}
    g = np.zeros(119)                 # raw-unit perceived shift per metre of cue: delta_o = g * cue
    for r in (0,1):
        b=50*r; d = joints_dq[(nm,r)]*(2.0/0.028)*scale
        g[19+b:26+b] = -d; g[26+b:33+b] = d*SINBAR[r]; g[33+b:40+b] = -d*COSBAR[r]; g[56+b] = -2.0*scale
    v = W['W0'] @ (g/SD)              # (256,) effect on pre-activations per metre of cue
    for j,c in CUE_C.items(): W['W0'][:,j] += v*c*SD[j]
    W['b0'] += v*(sum(c*MU[j] for j,c in CUE_C.items()) + CUE_0)
    return W
def edit_drive(W, k=7, m=150, amps=(0.42,0.60), kappa=2.0):
    W = {kk: v.copy() for kk,v in W.items()}
    _,_,H0s,_,H1s,_ = policy_forward(W, Os)
    W['b1'] += W['W1'][:,k]*H0s[:,k].mean(); W['W1'][:,k] = 0.0     # mean-ablate old h0_k
    W['b2'] += W['W2'][:,m]*H1s[:,m].mean(); W['W2'][:,m] = 0.0     # mean-ablate old h1_m
    # h0_k = tanh(kappa*(s - 0.5)), s = cue/CUE_T, cue linear in normalised inputs
    W['W0'][k,:] = 0.0
    for j,c in CUE_C.items(): W['W0'][k,j] = kappa*c*SD[j]/CUE_T
    W['b0'][k] = kappa*((sum(c*MU[j] for j,c in CUE_C.items()) + CUE_0)/CUE_T - 0.5)
    W['W1'][m,:] = 0.0; W['W1'][m,k] = 1.0; W['b1'][m] = 0.0
    lo = np.tanh(np.tanh(-kappa*0.5)); hi = np.tanh(np.tanh(kappa*0.5)); span = hi-lo
    for r in (0,1):
        dvec = amps[r]*Jz[r]/np.abs(Jz[r]).max()
        W['W2'][8*r:8*r+7, m] = dvec/span
        W['b2'][8*r:8*r+7] -= dvec/span*lo
    return W
WA = edit_perception(Wc); WB = edit_drive(Wc); WC = edit_drive(edit_perception(Wc), amps=(0.42*0.75,0.60*0.75))
KH = {0:0.285, 1:0.345}
def report(Wn, nm):
    out=[]
    for env,D in [('TR',tr),('TG',tg)]:
        O_ = D['obs'].reshape(-1,119)[::5]
        da = np.abs(policy_act(Wn,O_)-policy_act(Wc,O_)).mean()
        hm = D['phases'][...,2]&D['phases'][...,3]&D['phases'][...,4]; Oh_ = D['obs'][hm][::3]
        c0_ = cmd_world(Oh_, Wc); c1_ = cmd_world(Oh_, Wn)
        dh = [ (c1_[r][:,2]-c0_[r][:,2]).mean()/KH[r] for r in (0,1)]
        out.append(f'{env}: mean|da| {da:.3f} hold dh r0 {dh[0]*100:+.1f}cm r1 {dh[1]*100:+.1f}cm')
    print(f'{nm:14s}', ' || '.join(out))
for Wn,nm in [(WA,'A percept'),(WB,'B drive'),(WC,'C A+0.75B')]: report(Wn,nm)
```