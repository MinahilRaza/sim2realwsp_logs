HYPOTHESIS: The target pot is ~20% larger and heavier (bar/rim/wall 2.8 cm higher, 1.4 cm further out relative to the robots). The policy's shoulder-driven descend-and-retract approach reaches rim/bar-top level before its fingers straddle the bar and wedges; the heavier pot does not yield and the saturated shoulder keeps pressing down. The proprioceptive hold set-point leaves the bottom marginal.

Run 72 shows the policy's own gripper pre-activation is a clean readiness signal:
- far approach: −1.1/−0.8/−1.0,
- wedges: −0.5 to −0.8,
- the 3 steps before grasp onset: +0.9,
- lift/hold: +0.5 to +1.06.

So I can couple each arm's descent drive to its own grasp readiness with an exact linear W2/b2 edit: Δpre_j = k_j·(grip_pre − c_r), with c_r the hold-state value (r0 ≈ 1.0, r1 ≈ 0.55), so hold and grasp are nearly unaffected. Slowing only the shoulder also slows the retract, which explains run 65's failure, so I also couple the elbow: elbow flexion (j4−) adds retract, and its extra descent is offset by de-saturating the shoulder. I will test this in the surrogate, with and without the ideal translation, for (k2, k4) = (1.25, 0), (1.25, 0.3), (1.25, 0.5). I also check the shift in hold-phase pre-activations on recorded hold states. Confirmation would be target crossing-ok and clean rates well above the original 0.11/0.23 without losing grasp-zone arrival or training performance.

```python
CREF = {0: 1.0, 1: 0.55}
def W_couple(W, k2, k4, cref=CREF, joints=(1, 3)):
    W = {k: v.copy() for k, v in W.items()}
    for r in (0,1):
        gi = 8*r+7
        for j, k in zip(joints, (k2, k4)):
            if k == 0: continue
            W['W2'][8*r+j] += k*W['W2'][gi]; W['b2'][8*r+j] += k*(W['b2'][gi] - cref[r])
    return W
for (k2, k4) in [(0, 0), (1.25, 0), (1.25, 0.3), (1.25, 0.5)]:
    Wc_ = W_couple(Wo, k2, k4)
    for pnm, pf in [('', None), ('+transl', perceive_ideal)]:
        for gnm, O0 in [('TGT', O0_tg), ('TRAIN', O0_tr)]:
            TR, AC = surrogate_t(Wc_, O0, T=61, perceive=pf)
            summarize3(f"k2={k2} k4={k4}{pnm} {gnm}", TR)
    # hold-phase change of joint pre-activations (recorded hold states)
    for nm, O in [('TRAIN hold', Oh), ('TARGET hold', Oh_tg)]:
        d = preact(Wc_, O) - preact(Wo, O)
        print(f"     {nm}: median dpre j2 r0/r1 {np.median(d[:,1]):.2f}/{np.median(d[:,9]):.2f}  j4 {np.median(d[:,3]):.2f}/{np.median(d[:,11]):.2f}  (p10..p90 j2 r0 {np.percentile(d[:,1],10):.2f}..{np.percentile(d[:,1],90):.2f})")
```