HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.5 vs 1); the policy's learned velocity-damping terms are tuned for the critically damped arm and are ~2 action-units/(rad/s) too weak per robot0 joint, so robot0 overshoots and knocks/tilts the pot.

No existing unit is a clean velocity detector, so I now build the explicit damping pathway: free the 7 cheapest units in each layer (moving their mean contribution into the next bias), then write for each robot0 joint j: h0 = tanh(1.5·v_j), h1 = tanh(h0), Δa_j = −(c/1.5)·h1 with a uniform c = 2 action-units per rad/s (the model's requirement is 1.3–1.9 depending on the joint's existing damping; I round up slightly for robustness against ζ being lower than 0.5 — I'll verify in the model that the total damping stays stable for ζ∈{0.4,0.5,0.6}). Offline checks that should show it works: (a) finite-difference slopes rise to ≈ c0−2 per joint; (b) robot1/gripper actions on training states change only by the ablation cost (~0.03); (c) in target episode 0's overshoot phase, the edited robot0 actions oppose the joint velocities; (d) the closed-loop model shows training-like velocity decay and pulse displacement. I'll build it in memory first (no save yet).

```python
def build_damping(c_vec, alpha=1.5, free0=free0, free1=free1):
    Wb = {k: load_original(k).copy() for k in NAMES}
    H0a = np.tanh(X_all@Wb['W0'].T + Wb['b0']); H1a = np.tanh(H0a@Wb['W1'].T + Wb['b1'])
    m0a = H0a.mean(0); m1a = H1a.mean(0)
    for m in free1: Wb['b2'] = Wb['b2'] + Wb['W2'][:,m]*m1a[m]; Wb['W2'][:,m] = 0.0
    for k in free0: Wb['b1'] = Wb['b1'] + Wb['W1'][:,k]*m0a[k]; Wb['W1'][:,k] = 0.0
    std = np.sqrt(NORM['obs_var'][40:47]); mean = NORM['obs_mean'][40:47]
    for j in range(7):
        k = free0[j]; m = free1[j]
        Wb['W0'][k,:] = 0.0; Wb['W0'][k,40+j] = alpha*std[j]; Wb['b0'][k] = alpha*mean[j]   # pre0 = alpha * v_j
        Wb['W1'][m,:] = 0.0; Wb['W1'][m,k] = 1.0; Wb['b1'][m] = 0.0                         # h1 = tanh(tanh(alpha v_j))
        Wb['W2'][:,m] = 0.0; Wb['W2'][j,m] = -c_vec[j]/alpha
    return Wb
c_vec = np.full(7, 2.0)
WB = build_damping(c_vec)
# (a) slopes
SB = diag_slopes(WB, Xs); print("(a) edited diag slopes /(rad/s):", (np.diag(SB[:7])/np.sqrt(NORM['obs_var'][40:47])).round(2), " original:", (np.diag(diag_slopes(W,Xs)[:7])/np.sqrt(NORM['obs_var'][40:47])).round(2))
# (b) action changes on training states
aB = actions_from(WB, Xs); dB = aB - a_orig
print("(b) train mean|da| per action:", np.abs(dB).mean(0).round(3))
print("    train: frac sign flips (|a|>0.2 both):", [(np.sign(aB[:,i])!=np.sign(a_orig[:,i]))[(np.abs(aB[:,i])>0.2)&(np.abs(a_orig[:,i])>0.2)].mean().round(3) for i in range(16)])
# (c) target ep0 steps 12..34
print("(c) target ep0: step | v0 (rad/s) | orig a0 | edited a0")
for t in range(12,36,2):
    o = tg['obs'][0,t]; xo = normalize(o[None])
    print(t, o[40:47].round(2), np.clip(preclip_from_x(W,xo),-1,1)[0,:7].round(2), np.clip(preclip_from_x(WB,xo),-1,1)[0,:7].round(2))
# (d) model
c0 = np.array([3.89,0.06,1.66,4.21,3.9,2.13,1.62])
for z in [0.4,0.5,0.6]:
    print(f"(d) zeta={z}: vdecay per joint", [round(pulse_disp(z,c0[j]+2)[1],2) for j in range(7)], " disp", [round(pulse_disp(z,c0[j]+2)[0],4) for j in range(7)])
print("    train zeta=1 original: vdecay", [round(pulse_disp(1.0,c0[j])[1],2) for j in range(7)], " disp", [round(pulse_disp(1.0,c0[j])[0],4) for j in range(7)])
print("    train zeta=1 edited  : vdecay", [round(pulse_disp(1.0,c0[j]+2)[1],2) for j in range(7)], " disp", [round(pulse_disp(1.0,c0[j]+2)[0],4) for j in range(7)])
```