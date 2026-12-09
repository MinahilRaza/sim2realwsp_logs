HYPOTHESIS: The near-goal 4–5 Hz oscillation on the robot is driven by the policy's velocity read-outs (joint velocities and fingertip velocity, plus the rattling gripper velocity f1x qd). Their high-frequency loop gain is too large for the robot's command path (`predict(0.2)` passing ~80% of the filtered target directly, sampled at ~9.2 Hz near the policy's natural 5 Hz dither).

The refits show the robot plant estimate at 4–5 Hz is reasonably stable across model orders and across approach versus hold segments. sh0, sh1, wr0 and wr1 agree within ~30%. el0 and el1 have about 2× higher gain in the hold segments at 5 Hz, and the "all" fit used so far is close to the hold fit. So the margin numbers are usable. One gap remains: H was linearised at the robot's oscillating states, where the network may be partly saturated. After a fix the arm will be calm, and the policy's local slopes there might be larger. Next I will compute the robot loop using H linearised at calm training hold states (velocities near zero), for the original and for edits κ_v = 0.7, 0.6, 0.5 (f1x qd zeroed). This is the small-amplitude stability question: if the calm-state robot loop is still ≥1 at κ=0.6, the edit must be stronger or different.

```python
for kv in [1.0,0.7,0.6,0.5,0.4]:
    Wd=make_edit(kv,0 if kv<1 else 1)
    Jr=jac_W(Wd,S_tr[idx_tr])
    Hcalm=H_from_J(S_tr[idx_tr],Jr,fq,0.0218)
    E_calm_on_tg=loop_eigs(Hcalm,G_tg,0.0218)
    Jt=jac_W(Wd,S_tg[idx_tg]); E_osc_on_tg=loop_eigs(H_from_J(S_tg[idx_tg],Jt,fq,0.0218),G_tg,0.0218)
    a=crossing_summary(E_calm_on_tg,1.5,10); b=crossing_summary(E_osc_on_tg,1.5,10); c=crossing_summary(E_calm_on_tg,0.3,1.5)
    Hm_c=Hcalm.mean(0); fi=np.argmin(np.abs(fq-4.9))
    print(f'kv={kv}: robot loop with calm-state H: {a[0]:.2f}@{a[1]:.1f}Hz (low {c[0]:.2f}) | with oscillating-state H: {b[0]:.2f}@{b[1]:.1f}Hz | calm |H*half| diag @4.9Hz', np.round(np.abs(np.diag(Hm_c[fi,:6,:]))*half,1))
```