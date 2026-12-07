HYPOTHESIS: The target pot is ~20% larger and heavier (bar/rim/wall 2.8 cm higher, 1.4 cm further out relative to the robots). On its shoulder-driven descend-and-retract approach, the policy's inner finger must pass over the pot wall with the fingertip above the rim, which it does with too little clearance from the relatively lower start, so it wedges. The proprioceptive hold set-point leaves the bottom marginal.

Run 75 shows the calibrated wedge metric discriminates weakly. It predicts P(no wedge) 0.61 for the original policy in the target, versus a real success of ≈27%, so it understates the target's severity: the heavier pot does not yield in wedges. Two further findings matter:
- Shoulder row scaling would lower the hold equilibrium by 1.3-4.5 cm, so it is rejected.
- The full translation raises the hold command by only +1.4/+1.8 mm/step, because its 1.4 cm out-shift cancels most of the vertical effect. The vertical-only translation should therefore be the hold fix; I will verify that.

The remaining lever for the wedge is a gated clearance correction (the fallback). Saturation means it must act by strongly de-saturating the shoulder, with elbow flexion keeping the retract. I will test it ideally in the surrogate, applied pre-clip exactly as weights would act:
- the gate is "eef within 13.5 cm of the pot axis (inner finger over the pot/wall) AND less than 3.5 cm above the bar AND gripper open",
- Δpre_j2 = −k2·G and Δpre_j4 = −k4·G.

If wall-zone violations and P(wedge) drop sharply while the grasp zone is still reached in both environments, it is worth building. I also print the hold effect of the vertical-only translation.

```python
def make_gate_tf_pre(k2=3.0, k4=0.5, zc=0.035, rho=0.135, ramp=0.01):
    # operates on PRE-CLIP outputs, as a weight edit would
    def gate(O, r):
        e = O[:, cs[r][3]]; p = O[:, 0:3]; rh = np.linalg.norm((e-p)[:, :2], axis=1)
        rel_up = -O[:, sl('gripper%d_to_handle%d'%(r,r))][:, 2]
        g = O[:, sl('robot%d_gripper_qpos'%r)][:, 0]
        return np.clip((zc - rel_up)/ramp + 0.5, 0, 1) * (rh < rho) * (g > 0.03)
    return gate, k2, k4
def surrogate_pre(W, O0, T=61, gate_spec=None, perceive=None):
    global policy_act
    pa = policy_act
    def new_pa(W_, O_):
        Oin = perceive(O_) if perceive is not None else O_
        x, pre0, h0, pre1, h1, out = policy_forward(W_, Oin); out = np.asarray(out).copy()
        if gate_spec is not None:
            gate, k2, k4 = gate_spec
            for r in (0,1):
                G = gate(O_, r); out[:, 8*r+1] -= k2*G; out[:, 8*r+3] -= k4*G
        return np.clip(out, -1, 1)
    policy_act = new_pa
    try: return _surr_core(W, O0, T=T)
    finally: policy_act = pa
pv = lambda O: perceive_ideal(O, kout=0.0)
dv = vz_both(Wo, pv(Oh_tg)) - vz_both(Wo, Oh_tg)
print(f"vertical-only translation, TARGET hold: d v_up cmd r0 {np.median(dv[:,0])*1000:.2f} r1 {np.median(dv[:,1])*1000:.2f} mm/step -> approx shift {np.median(dv.mean(1))*1000/0.28:.1f} mm")
for nm, gs, pf in [('none', None, None), ('vtransl', None, pv), ('vtransl+gate k2=3 k4=0', make_gate_tf_pre(3.0, 0.0), pv),
                   ('vtransl+gate k2=3 k4=0.5', make_gate_tf_pre(3.0, 0.5), pv), ('vtransl+gate k2=4 k4=0.8', make_gate_tf_pre(4.0, 0.8), pv)]:
    for gnm, O0 in [('TGT', O0_tg), ('TRAIN', O0_tr)]:
        TR, AC = surrogate_pre(Wo, O0, T=61, gate_spec=gs, perceive=pf)
        summarize4(f"{nm} {gnm}", TR)
```