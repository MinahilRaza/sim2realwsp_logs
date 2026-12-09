HYPOTHESIS: The near-goal 4–5 Hz oscillation on the robot is driven by the policy's velocity read-outs (joint velocities and fingertip velocity, plus the rattling gripper velocity f1x qd). Their high-frequency loop gain is too large for the robot's command path (`predict(0.2)` passing ~80% of the filtered target directly, sampled at ~9.2 Hz near the policy's natural 5 Hz dither).

The perturbation table shows the edit keeps a high-band margin of 0.41–0.60 for nominal and lower plant gain, with up to 2 extra steps of delay. The original drops to 0.01–0.24 under those conditions. The ×1.4 rows are not interpretable with this measure, though. min|1−λ| cannot tell a locus that stays inside 1 from one that crosses phase 0 beyond 1, and the original's "0.33" at ×1.4 is most likely an eigenvalue already past the critical point. I will redo the robustness check with the gain-margin view instead: in each band, the largest eigenvalue magnitude among loci at phase ≈ 0 (within ±15°). Values ≥ 1 mean instability. For the edit to count as robust, it should stay below 1 in all nine plant variants, with clear room in the nominal case.

```python
def cross_mag(E, lo, hi, tol=15):
    m=0.0
    for fi,f in enumerate(fq):
        if f<lo or f>hi: continue
        for lam in E[fi]:
            if abs(np.angle(lam,deg=True))<tol: m=max(m,abs(lam))
    return m
print('max |lam| at phase~0  [low 0.3-2 | mid 2-4 | high 4-10]  (osc H / calm H); >=1 means unstable')
for gs in [0.7,1.0,1.4]:
    for ex in [0,1,2]:
        s=f'gain x{gs} +{ex} steps: '
        for name in ['orig','A kv0.5']:
            Ho,Hc=Hs_cache[name]
            Eo=loop_eigs_pert(Ho,G_tg,0.0218,gs,ex); Ec=loop_eigs_pert(Hc,G_tg,0.0218,gs,ex)
            s+=f"{name}: [{cross_mag(Eo,0.3,2):.2f}|{cross_mag(Eo,2,4):.2f}|{cross_mag(Eo,4,10):.2f}]/[{cross_mag(Ec,0.3,2):.2f}|{cross_mag(Ec,2,4):.2f}|{cross_mag(Ec,4,10):.2f}]  "
        print(s)
```