HYPOTHESIS: The target cube is larger and much heavier. In carry, the extra payload torque makes the arm sag (~3.5 mm), and the network's reaction to the larger cube's wider finger reading lowers it a further ~2 mm or more. Weak target episodes end at the 0.84 m threshold; ep2 fails separately from an approach collision.

Two independent routes now converge. The network's own size-perception response (R_clo's carry action change, F_size), added through the grasp gate on top of E1, predicts +5.2 mm median target rise. E2's extra 0.45·dA predicts +5.0 mm. Both leave approach unchanged (p99 ≤ 0.005), don't touch the gripper command, and put all 19 held target episodes above 0.84 (min 0.8443 vs 0.8433). E1+F_size does this with a 4 mm sideways shift and larger changes on joints 0, 2 and 6. E2 achieves it purely along the gravity-load direction. So E2 stays the preferred edit. Its 1.45 factor is supported independently: matching F_size's height effect along dA gives about 1.49. The context reset left my notes stale and dA's derivation unrecorded. So this run does two things:
1. Rewrites notes.md with the validated 7-D equilibrium results and the alternatives compared.
2. Re-derives dA from scratch with a simple joint-dynamics model of the data. The model is Δv = A·a + B·v + c, fit on training carry steps; the extra load equals the action offset that cancels the mean model residual on target carry.

If this gives roughly dA (lift-equivalent Jz·δa ≈ 0.07, dominated by joints 1, 3, 5), the load estimate behind E1/E2 is confirmed.

```python
notes_txt = r'''# Notes (task: repair Lift policy for TARGET env)  [rewritten after run 55]
## Findings
- Target cube LARGER (half 2.40-2.50 cm vs 2.00-2.20) and HEAVIER (extra load = action offset dA=[0,-0.093,-0.006,0.048,0,0.046,-0.002], Jz.dA=0.069).
- Target failures: ep2 (approach collision -> no grasp, regrasp loop, cube never lifted; this mode never occurs in train, where all 9/100 failures are drops after lifting), ep10/ep15 (final z 0.837, carry too low). Several marginal: ep1 0.843, ep3/8/9 ~0.846.
- 1-D raise counterfactual (min-norm along Jz) OVERSTATES gain response (gives E1 rise 11.5 mm) - discard.
- 7-D equilibrium model (run 48-49): kinematic Jacobian Jk (18x7) fitted on carry data (R2>0.97), policy sensitivity M=da/dq per episode, equilibrium shift dq=-M^-1 F.
  Validated: load sag + non-arm perception terms predict median carry gap -9.4 mm vs observed -9.2 mm (target vs train twin).
  Decomposition (median): load -3.5 mm; finger qpos perception -4.4 mm (twin substitution; up to -26 mm ep15); offset/cube quat ~0.
- Gate unit h1[125] turns on at first two-pad contact (median -1/-2 steps), lift-off 5-6 steps later; gate-on w/o grasp 3.5% (train) / 3.9% (target) of gate-on steps (collision episodes).
- Around gate-on policy j1 actions swing +0.85 -> -0.9 (often saturated); target lift command weaker (j1 ~ -0.35..-0.6 vs -0.85).
## Edits compared (predicted with 7-D model, rise = carry dz median [range])
- E1 = dA gated by unit 125 (W2[:7,125]+=dA/2, b2[:7]+=dA/2): rise target 3.5 [2.9,4.8], train 3.1; approach p99|da| 0.004; target pred min final z 0.8413; train <0.84: 4/95 (drop eps).
- E2 = 1.452*dA gated (SAVED, /work/best_2 == /work/edited): rise target 5.0 [4.2,7.0], train 4.5; approach p99 0.005; target pred min 0.8433, 5th pct 0.8440.
- E1+F_size (network's own size-recalibrated finger response, gated): rise 5.2 [4.1,7.7] but dx -4 mm, larger joint 0/2/6 changes; target min 0.8443. Equivalent height to E2 -> supports E2 factor (~1.49 equivalent).
- Input recalibrations of finger reading: R_add (shift 3.5mm) / R_mul (x0.857): approach mean|da| 0.07/0.12 -> rejected. R_clo (closure scaled k=1.231 around fully-open): approach mean 0.003 but regrasp (closed-on-nothing) states change 0.25 and a7 drops; rise only 2.1 mm -> rejected.
- Scale 2.6 (restore full train height): increment -0.24 on j1 ~ size of carry actions -> too large without simulator, rejected.
- Alt C (perceived height via b0): approach changes 0.03-0.04 -> rejected (earlier).
## Current best: E2 (saved). Expected target ~90-95% (residual: approach collisions ~5%, drops).
'''
with open('/work/notes.md','w') as f_: f_.write(notes_txt)
# --- independent re-derivation of the extra load from joint dynamics (model of data) ---
fv = OBS_FIELDS['joint_vel']
def carry_steps(D_, h):
    O = D_['obs']; A_ = D_['actions']; X_l, Y_l = [], []
    for e in range(O.shape[0]):
        t_ = np.arange(150, 499)
        m_ = (h[e, t_, 125] > 0.9) & (O[e, t_, 2] > 0.835) & (O[e, t_+1, 2] > 0.835)
        t_ = t_[m_]
        if len(t_) < 10: continue
        v = O[e, t_][:, fv]; v1 = O[e, t_+1][:, fv]
        X_l.append(np.c_[A_[e, t_, :7], v, np.ones(len(t_))]); Y_l.append(v1 - v)
    return np.concatenate(X_l), np.concatenate(Y_l)
Xtr_, Ytr_ = carry_steps(tr, h1tr); Xtg_, Ytg_ = carry_steps(tg, h1tg)
Cm, *_ = np.linalg.lstsq(Xtr_, Ytr_, rcond=None)      # (15,7)
res_tr = Ytr_ - Xtr_ @ Cm; res_tg = Ytg_ - Xtg_ @ Cm
r2_ = 1 - res_tr.var(0)/Ytr_.var(0)
Aact = Cm[:7].T                                      # dv per unit action (7x7)
dA_re = np.linalg.solve(Aact, -res_tg.mean(0))       # action offset that cancels the target residual = extra load
print('fit n train %d target %d, R2 per joint' % (len(Xtr_), len(Xtg_)), r2_.round(3))
print('dA re-derived:', dA_re.round(4), ' Jz.dA_re %.4f' % (Jz@dA_re))
print('dA stored    :', dA.round(4), ' Jz.dA    %.4f' % (Jz@dA))
# bootstrap over target episodes for uncertainty
rng = np.random.default_rng(0); boots = []
ep_id = np.concatenate([np.full(n_, e) for e, n_ in enumerate([((h1tg[e, 150:499,125]>0.9)&(O_tg[e,150:499,2]>0.835)&(O_tg[e,151:500,2]>0.835)).sum() for e in range(20)]) if n_ >= 10])
for b_ in range(200):
    pick = rng.choice(np.unique(ep_id), len(np.unique(ep_id)))
    rr = np.concatenate([res_tg[ep_id == p_] for p_ in pick]).mean(0)
    boots.append(Jz @ np.linalg.solve(Aact, -rr))
print('Jz.dA_re bootstrap 5/50/95 pct:', np.percentile(boots, [5,50,95]).round(4))
```