HYPOTHESIS: The near-goal 4–5 Hz oscillation on the robot is driven by the policy's velocity read-outs (joint velocities and fingertip velocity, plus the rattling gripper velocity f1x qd). Their high-frequency loop gain is too large for the robot's command path (`predict(0.2)` passing ~80% of the filtered target directly, sampled at ~9.2 Hz near the policy's natural 5 Hz dither).

The time-averaged hold point is unchanged by the edit: the mean shift of the commanded fingertip over the last 2 s is 0.03 cm (max 0.08 cm), with zero net component toward or away from the goal. The commanded-tip-to-goal distance is 3.52 vs 3.51 cm. So the 0.5 cm per-step change seen earlier is purely the removed dither. Next I will check robustness to plant variation, since target episodes may run with somewhat different latency or arm response. I will perturb the fitted robot plant: gain ×0.7 and ×1.4, extra pure delay of 0, 1 and 2 policy steps (up to ~0.044 s). For each, I will compare the minimum return difference of the original and edited policies in each band, using the oscillating-state and calm-state H. The edit is robust if it keeps a clear high-band margin (say > 0.2) across these variations while the original is at or past instability in most of them.

```python
def loop_eigs_pert(Hs, Gd, T, gscale=1.0, extra_steps=0):
    G=np.stack([arx_freq(*Gd[j],fq,T) for j in range(6)],1)*gscale*np.exp(-1j*2*np.pi*fq*T*extra_steps)[:,None]
    return np.array([np.linalg.eigvals(np.diag(G[fi])@(Hs[:,fi,:6,:].mean(0)*half[:,None])) for fi in range(len(fq))])
Hs_cache={}
for name,Wd in [('orig',W_orig),('A kv0.5',Wc)]:
    Jt=jac_W(Wd,S_tg[idx_tg]); Jr=jac_W(Wd,S_tr[idx_tr])
    Hs_cache[name]=(H_from_J(S_tg[idx_tg],Jt,fq,0.0218), H_from_J(S_tr[idx_tr],Jr,fq,0.0218))
print('min|1-lam| [low 0.3-2 | mid 2-4 | high 4-10] for (osc H / calm H)')
for gs in [0.7,1.0,1.4]:
    for ex in [0,1,2]:
        s=f'gain x{gs} +{ex} steps: '
        for name in ['orig','A kv0.5']:
            Ho,Hc=Hs_cache[name]
            Eo=loop_eigs_pert(Ho,G_tg,0.0218,gs,ex); Ec=loop_eigs_pert(Hc,G_tg,0.0218,gs,ex)
            s+=f"{name}: [{band_min(Eo,0.3,2)[0]:.2f}|{band_min(Eo,2,4)[0]:.2f}|{band_min(Eo,4,10)[0]:.2f}]/[{band_min(Ec,0.3,2)[0]:.2f}|{band_min(Ec,2,4)[0]:.2f}|{band_min(Ec,4,10)[0]:.2f}]  "
        print(s)
```