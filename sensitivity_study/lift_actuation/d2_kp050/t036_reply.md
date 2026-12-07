HYPOTHESIS: The 2-step action delay destabilises the policy's position-holding feedback loop: the oscillatory closed-loop mode at about 0.115 cycles/step (period about 9 steps) has |λ| ≈ 1.08 with the target plant vs 1.01 with the training plant. The resulting arm wobble feeds through the joint_vel → gripper pathway into runs of "open" commands that loosen the grip and drop the cube, and it adds to the early, high grasp.

Separating oscillatory from drift modes localises the instability. In the 0.04-0.2 cycles/step band the training plant gives |λ| = 1.013 (marginal, matching no visible wobble) and the target plant 1.084 at 0.115 cycles/step (matching the observed period of about 9-12 steps). Removing the policy's position feedback brings the target mode back to 1.013, halving it gives 1.035, while removing or halving the velocity feedback helps less (1.056 / 1.045). So the delayed position loop is the main destabiliser. The textbook remedy for a delayed proportional loop is to feed it the predicted position at application time, i.e. the look-ahead q + τ·v. The earlier evaluation of the look-ahead used "largest |λ|", which mixed in the Nyquist band, so I'll re-evaluate candidates with band-separated metrics: the oscillatory band (0.04-0.2) and the high-frequency band (0.2-0.5), for both plants. Candidates are look-ahead with τ = 0.05 and 0.1 s (the latter equals the delay) and position-only look-ahead (q and its derived fields, excluding gripper). A look-ahead that brings the target oscillatory mode to about 1.0 or below without pushing the high-frequency band above 1 would be the cause-addressing fix.

```python
def band_modes(ev):
    fr=np.abs(np.angle(ev))/(2*np.pi); mag=np.abs(ev)
    def mx(lo,hi):
        m=(fr>=lo)&(fr<=hi); return mag[m].max() if m.any() else 0.0
    return mx(0.0,0.04), mx(0.04,0.2), mx(0.2,0.5)
def eval_bands(W, S, phase, plants_, nsamp=60, seed=3):
    idx=np.random.default_rng(seed).choice(len(S),nsamp,replace=False); out={k:[] for k in plants_}
    for i in idx:
        o=S[i]; Cq,Cv,Ca=C_matrices(o,phase)
        Jq=policy_jac_dirs(W,o,Cq,1e-3); Jv=policy_jac_dirs(W,o,Cv,1e-3); Ja=policy_jac_dirs(W,o,Ca,1e-2)
        for k,(kp,kd,c,d) in plants_.items(): out[k].append(band_modes(np.linalg.eigvals(closed_loop(Jq,Jv,Ja,kp,kd,c,d))))
    return {k:np.median(np.array(v),0).round(3) for k,v in out.items()}
cands={'orig':Worig,
       'look0.05':fold_predictor(build_M(0.05)),
       'look0.1':fold_predictor(build_M(0.1)),
       'look0.1_posonly':fold_predictor(build_M(0.1,fields=('q','cs','eef','g2c','quat')))}
for phase,S in [('hold',Shold_tg),('approach',Sapp_tg)]:
    for nm,W in cands.items():
        print(phase, nm, '(drift, osc 0.04-0.2, high 0.2-0.5):', eval_bands(W,S,phase,pl))
```