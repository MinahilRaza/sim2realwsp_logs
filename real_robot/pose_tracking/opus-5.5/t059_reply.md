HYPOTHESIS: Two mechanisms. (1) The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity-feedback read-outs (joint velocities, fingertip velocity and the rattling gripper velocity) having too much high-frequency gain for the robot's command path. (2) About 20% of the policy's error correction was delegated to body motion that never happens with the body held fixed. Edit C addresses both, but the independent code-based plant model says its high-frequency margin is thinner than the ARX model suggested.

The code-plus-step-test model confirms the qualitative diagnosis independently:
- Original robot loop: 1.62–1.71 at phase 0 in the high band, i.e. unstable.
- C on the robot: 0.86–0.88, stable.
- Training (small-signal, no acceleration limiter): orig 2.82, C 1.40. As linear models both are unstable, which is consistent with the small dither seen in training; there the 8 rad/s² limiter caps it at ±0.008 rad. The robot path has no comparable cap, because `predict(0.2)` passes ~86% of the goal directly.

The model disagrees with the ARX on the margin. Its small-signal robot gain at 4–5 Hz (0.11–0.25) is about 2× the ARX's large-signal estimate, so C leaves only ~12% margin rather than ~40–50%. A plant 1.4× stronger would then be unstable again. To be robust under the more pessimistic model, I will evaluate stronger velocity scaling κ ∈ {0.5, 0.4, 0.35, 0.3} (gripper velocity 0, err ×1.35) under both plant models: nominal and gain ×1.4 for code-based, nine variants for ARX. I will also check the approach shift and the low-band margins. The aim is the κ at which the code-based model also shows a clear margin (≤ ~0.75 nominal, < 1 at ×1.4) without degrading the other bands.

```python
def build(kv, kerr=1.35):
    Wd=make_edit(kv,0.0); Wd['W0'][:,ERR_COLS]*=kerr; return Wd
for kv in [0.5,0.4,0.35,0.3]:
    Wd=build(kv)
    Jt=jac_W(Wd,S_tg[idx_tg]); Jr=jac_W(Wd,S_tr[idx_tr])
    Ho=H_from_J(S_tg[idx_tg],Jt,fq,0.0218); Hc=H_from_J(S_tr[idx_tr],Jr,fq,0.0218)
    code=[]; 
    for gs in [1.0,1.4]:
        for H_ in (Ho,Hc):
            E=loop_code(H_,Gr*gs); code.append((cross_mag(E,0.3,2),cross_mag(E,2,4),cross_mag(E,4,10)))
    arxw=0
    for gs in [0.7,1.0,1.4]:
        for ex in [0,1,2]:
            for H_ in (Ho,Hc): arxw=max(arxw,cross_mag(loop_eigs_pert(H_,G_tg,0.0218,gs,ex),0.3,10))
    print(f'kv={kv}: code-robot nominal osc/calm high {code[0][2]:.2f}/{code[1][2]:.2f} (low {max(code[0][0],code[1][0]):.2f}, mid {max(code[0][1],code[1][1]):.2f}); x1.4 high {code[2][2]:.2f}/{code[3][2]:.2f} low {max(code[2][0],code[3][0]):.2f} mid {max(code[2][1],code[3][1]):.2f} | ARX worst of 9: {arxw:.2f}')
    approach_effect(Wd,tr,range(100),f'   kv={kv} TRAIN approach')
```