HYPOTHESIS: The policy's velocity-feedback pathways (joint velocities qd and fingertip velocity tip_vel in its observation history) give its near-goal loop too much gain at 4–6 Hz for the robot's command path. With the fitted robot plant, the loop has an eigenvalue of magnitude ≈1.1 at phase 0 near 4.6–4.8 Hz (unstable, matching the observed 4.2–5 Hz oscillation), whereas training has ≈0.85 at 5.5–5.8 Hz (stable but lightly damped, matching the small training dither).

The loop model reproduces both environments. Target loop eigenvalue at phase ~0: |λ| ≈ 1.09–1.12 at 4.6–4.8 Hz, i.e. a predicted oscillation at the observed frequency. Training: |λ| ≈ 0.85 at 5.5–5.8 Hz, stable. Scaling both velocity pathways by 0.7 brings the target loop to ≈0.8 (about training's margin); 0.5 gives ≈0.58. Next I will separate the contributions: qd only, tip_vel only, and the action-history recursion. I will also check the low-frequency band (0.3–1.5 Hz) for any new near-unity crossing, which would mean the edit harms the slow settling dynamics. This tells me which pathway to edit and whether a velocity-only edit leaves low-frequency behaviour intact.

```python
def crossing_summary(E, lo, hi, tol=20):
    best=0; fbest=None
    for fi,f in enumerate(fq):
        if f<lo or f>hi: continue
        for lam in E[fi]:
            if abs(np.angle(lam,deg=True))<tol and abs(lam)>best: best=abs(lam); fbest=f
    return best, fbest
Gtg_cache=None
for (kqd,ktv,kact) in [(1,1,1),(0.5,1,1),(1,0.5,1),(0.7,0.7,1),(0.5,0.5,1),(1,1,0.5),(1,1,0.0)]:
    Htg=H_from_J(S_tg[idx_tg],J_tg[idx_tg],fq,0.0218,kqd=kqd,ktv=ktv,kact=kact)
    Htr=H_from_J(S_tr[idx_tr],J_tr[idx_tr],fq,0.02,kqd=kqd,ktv=ktv,kact=kact)
    Etg=loop_eigs(Htg,G_tg,0.0218); Etr=loop_eigs(Htr,G_tr,0.02)
    s=f'kqd={kqd} ktv={ktv} kact={kact}: '
    for name,E in [('TG',Etg),('TR',Etr)]:
        lo=crossing_summary(E,0.3,1.5); hi=crossing_summary(E,1.5,10)
        s+=f"{name} low {lo[0]:.2f}@{lo[1]} high {hi[0]:.2f}@{hi[1]} | "
    print(s)
```