HYPOTHESIS: The target controller is weaker and delayed (kp ≈ 20 vs 50, 2-step action delay), so the arm runs at ~0.72× speed; the policy reads joint velocity as a progress/phase cue, so in the target it mis-times the grasp (fingers pre-close too early, toppling or missing the carton) and, to a lesser degree, releases early along the carry arc.

Two useful results: (1) ep9 is the premature-close syndrome too — the fingers closed to 0.018 at dz ≈ 0.07 while still 4–6 cm above grasp height, tilted the carton, and the later grasp of a toppled carton could never be lifted — so all 9 target failures trace back to approach timing (7) or marginal placement (2). (2) The rescaled target velocities stay inside the training range (99.9th percentiles match per joint, 0.013% of entries beyond the training max). But I also noticed that `policy_forward`'s last output is the pre-clip action (an "action" of +4.26 appeared), so my |Δa| and matched-neighbour joint-error numbers were computed on unclipped outputs and overstate changes where commands saturate. I will recompute those two metrics with clipping to [−1, 1] (the executed action) so the notes and the final report carry executed-action numbers; the sign-based gripper metrics are unaffected.

```python
clipA = lambda A: np.clip(A, -1, 1)
ao_tr, ae_tr, ao_tg, ae_tg = map(clipA, (a_tr_o, a_tr_e, a_tg_o, a_tg_e))
print('executed-action mean |da| (joints) by phase, TRAIN / TARGET:')
for k,nm in enumerate(names):
    mt=lab_tr==k; mg=lab_tg==k
    print(f'  {nm:14s} train {np.abs(ae_tr[:,:,:7]-ao_tr[:,:,:7])[mt].mean():.3f}  target {np.abs(ae_tg[:,:,:7]-ao_tg[:,:,:7])[mg].mean():.3f}   sign flips of joint cmds train {((np.sign(ae_tr[:,:,:7])!=np.sign(ao_tr[:,:,:7]))[mt]).mean():.3f} target {((np.sign(ae_tg[:,:,:7])!=np.sign(ao_tg[:,:,:7]))[mg]).mean():.3f}')
print('overall executed mean|da| joints: train %.3f target %.3f'%(np.abs(ae_tr[:,:,:7]-ao_tr[:,:,:7]).mean(), np.abs(ae_tg[:,:,:7]-ao_tg[:,:,:7]).mean()))
# matched-neighbour test with executed actions (approach, clean target states)
Atr_c = ao_tr[m_tr]; A_int_c = Atr_c[ind].mean(1)
Atg_oc = ao_tg[m_tg]; Atg_ec = ae_tg[m_tg]
print('\napproach matched-neighbour joint error (executed): orig %.3f edit %.3f'%(np.abs(Atg_oc[good,:7]-A_int_c[good,:7]).mean(), np.abs(Atg_ec[good,:7]-A_int_c[good,:7]).mean()))
for s in [1.2,1.6,2.0]:
    Ae = clipA(acts(make_W(s), tg['obs']))[m_tg]
    print(f'  s={s}: joint err {np.abs(Ae[good,:7]-A_int_c[good,:7]).mean():.3f}')
# per-joint
print('  per joint orig', np.abs(Atg_oc[good,:7]-A_int_c[good,:7]).mean(0).round(3), '\n            edit', np.abs(Atg_ec[good,:7]-A_int_c[good,:7]).mean(0).round(3))
# cosine agreement of direction of joint command vectors
cos = lambda A,B: (A*B).sum(1)/(np.linalg.norm(A,axis=1)*np.linalg.norm(B,axis=1)+1e-9)
print('  mean cosine(target action, intended): orig %.3f edit %.3f'%(cos(Atg_oc[good,:7],A_int_c[good,:7]).mean(), cos(Atg_ec[good,:7],A_int_c[good,:7]).mean()))
```