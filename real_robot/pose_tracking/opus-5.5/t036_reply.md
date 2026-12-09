HYPOTHESIS: The near-goal 4–5 Hz oscillation on the robot is driven by the policy's velocity read-outs (joint velocities and fingertip velocity, plus the rattling gripper velocity f1x qd). Their high-frequency loop gain is too large for the robot's command path (`predict(0.2)` passing ~80% of the filtered target directly, sampled at ~9.2 Hz near the policy's natural 5 Hz dither).

Alternative B (an explicit output low-pass in repurposed units) is clearly weaker for the same purpose. β = 0.5 only brings the robot loop to 0.86 (oscillating-state H). It needs β = 0.7 (≈0.06 s of extra lag on every action) to reach 0.64, and it pushes the critical frequency down to 3.7 Hz. Velocity read-out scaling reaches similar margins with no added lag and no change to the rest equilibrium, so A is the primary fix. Before fixing κ I want a more complete margin measure than "eigenvalue near phase 0". I will compute the minimum distance of the loop eigenvalues from the critical point 1 over all frequencies (0.3–10 Hz), for the original and κ = 0.7/0.6/0.5/0.4 (with f1x qd zeroed), on calm and oscillating H, plus B at β = 0.5/0.7. If lowering κ ever reduces this distance at low frequency (lost damping), that sets a lower bound on κ.

```python
def min_return_diff(E):
    dist=np.abs(1-E)   # nf x 9? (6 eig)
    i=np.unravel_index(np.argmin(dist),dist.shape)
    return dist[i], fq[i[0]]
def band_min(E, lo, hi):
    m=(fq>=lo)&(fq<=hi); dist=np.abs(1-E[m]); i=np.unravel_index(np.argmin(dist),dist.shape); return dist[i], fq[m][i[0]]
rows=[]
for kv in [1.0,0.7,0.6,0.5,0.4]:
    Wd=make_edit(kv,0 if kv<1 else 1)
    Jt=jac_W(Wd,S_tg[idx_tg]); Jr=jac_W(Wd,S_tr[idx_tr])
    Eo=loop_eigs(H_from_J(S_tg[idx_tg],Jt,fq,0.0218),G_tg,0.0218)
    Ec=loop_eigs(H_from_J(S_tr[idx_tr],Jr,fq,0.0218),G_tg,0.0218)
    Etr=loop_eigs(H_from_J(S_tr[idx_tr],Jr,fq,0.02),G_tr,0.02)
    print(f'A kv={kv}: min|1-lam| robot(osc) low{band_min(Eo,0.3,2)[0]:.2f} mid{band_min(Eo,2,4)[0]:.2f} high{band_min(Eo,4,10)[0]:.2f} | robot(calm) low{band_min(Ec,0.3,2)[0]:.2f} mid{band_min(Ec,2,4)[0]:.2f} high{band_min(Ec,4,10)[0]:.2f} | train low{band_min(Etr,0.3,2)[0]:.2f} mid{band_min(Etr,2,4)[0]:.2f} high{band_min(Etr,4,10)[0]:.2f}')
for beta in [0.5,0.7]:
    Eo=loop_eigs(H_lowpass(S_tg[idx_tg],J_tg[idx_tg],fq,0.0218,beta),G_tg,0.0218)
    Ec=loop_eigs(H_lowpass(S_tr[idx_tr],J_tr[idx_tr],fq,0.0218,beta),G_tg,0.0218)
    Etr=loop_eigs(H_lowpass(S_tr[idx_tr],J_tr[idx_tr],fq,0.02,beta),G_tr,0.02)
    print(f'B beta={beta}: min|1-lam| robot(osc) low{band_min(Eo,0.3,2)[0]:.2f} mid{band_min(Eo,2,4)[0]:.2f} high{band_min(Eo,4,10)[0]:.2f} | robot(calm) low{band_min(Ec,0.3,2)[0]:.2f} mid{band_min(Ec,2,4)[0]:.2f} high{band_min(Ec,4,10)[0]:.2f} | train low{band_min(Etr,0.3,2)[0]:.2f} mid{band_min(Etr,2,4)[0]:.2f} high{band_min(Etr,4,10)[0]:.2f}')
```