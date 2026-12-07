HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing (pre-clip ≈+3) that leaves the speed-limited lateral servo only ~12 steps before the fingertips reach rim level in the target (vs ~22 in training), so the gripper lands on the loop/rim 4-8 cm inside the bar and wedges.

The 20 strongly phase-flipping h1 units give a clean phase signal g: ≈0.8-1.0 throughout the approach, ≈0.5 around the grasp, ≈0 during lift/hold in both environments (and it stays high in the stalled target episodes, where the policy is indeed still "approaching"). I will now implement the edit as weights — subtract α·g from the two shoulder outputs (W2 rows 1 and 9 get −α·sgn/Z on the gate units, b2 gets the matching constant) — and evaluate it with the surrogate for α ∈ {1.5, 2, 2.5, 3} on target and training initial states (expected: later crossing, smaller inward offset in the target, training approach still crossing), and measure how much it changes the recorded hold-phase actions (expected: small, since g≈0 there).

```python
def gate_weights(alpha, base=None, rows=(1,9)):
    Wn = {n: (load_original(n).copy() if base is None else base[n].copy()) for n in NAMES}
    for row in rows:
        Wn['W2'][row, U] -= alpha*sgn/Z
        Wn['b2'][row] += alpha*(sgn*m_hold[U]).sum()/Z
    return Wn
Wg = gate_weights(2.0)
# check: pre-clip difference equals -alpha*g on recorded obs
x,pre0,h0,pre1,h1,out = policy_forward(Wd, O_tr[0,:60]); x2,_,_,_,_,out2 = policy_forward(Wg, O_tr[0,:60])
print('max |(out2-out)[:,1] + 2*g|', np.abs((out2-out)[:,1]+2*gate(h1)).max())
for alpha in [1.5,2.0,2.5,3.0]:
    evaluate(gate_weights(alpha), f'gate alpha={alpha}')
# effect on hold-phase actions (recorded train obs t>120 successes) and on target successes hold
for alpha in [2.0,3.0]:
    Wa=gate_weights(alpha); d=[]; d_tg=[]
    for e in succ_eps[:30]: d.append(np.abs(policy_act(Wa,O_tr[e,120:])-A_tr[e,120:])[:,[1,9]].mean())
    for k in range(20):
        if tg['success'][k]: d_tg.append(np.abs(policy_act(Wa,O_tg[k,250:])-A_tg[k,250:])[:,[1,9]].mean())
    print(f'alpha {alpha}: mean |Δ shoulder action| in hold: train {np.mean(d):.3f}, target successes {np.mean(d_tg):.3f}')
```