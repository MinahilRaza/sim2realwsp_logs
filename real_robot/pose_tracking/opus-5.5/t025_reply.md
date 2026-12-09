HYPOTHESIS: The policy's high-frequency feedback gain, carried by its joint-velocity (qd) and fingertip-velocity (tip_vel) inputs, is too high for the robot's command path. That path (`predict(0.2)` plus 10 Hz SDK trajectories) passes more 2–4 Hz motion than the training reference generator (e.g. el0 gain 0.54 vs 0.21 at 3 Hz) and adds ~50° more phase lag at 4–5 Hz, so the near-goal loop oscillates at 4–5 Hz.

The ARX plant models (fitted to the recorded data, not to weights) show two things. The robot's θ_des→q response has larger gain at 1–4 Hz than training for most joints (sh0 0.49 vs 0.09 and el0 0.54 vs 0.21 at 3 Hz), because the extrapolated `predict(0.2)` bypasses the reference smoothing. It also has more phase lag at 4–5 Hz (el0 −275° vs −221° at 4 Hz), from the 10 Hz sample-and-hold and the SDK trajectory. Next I will combine these plant models with the policy's linearised MIMO response (rad of command per rad of joint motion). I will compute the eigenvalue loci of the loop L(ω) = G(ω)·diag(half)·H(ω) from 0.3 to 10 Hz for training and target. Then I will repeat with the velocity pathways scaled by κ = 0.7, 0.5, 0.3 (an analysis of a hypothetical edit, not a weight search). If the target loop has an eigenvalue of magnitude ≥1 crossing phase 0 near 4–5 Hz, the training loop has a margin, and velocity scaling restores a margin in the target, that supports the velocity-pathway edit.

```python
def H_from_J(S, Jall, freqs, T, kq=1.0, kqd=1.0, kerr=1.0, ktv=1.0, kact=1.0):
    nS=S.shape[0]; out=np.zeros((nS,len(freqs),9,6),complex)
    for s in range(nS):
        q7=S[s,F['hist5_arm_q_rel']]+DEF; _,Jt=fk(q7); Jt=Jt[:,:6]; Js=Jall[s]
        for fi,f in enumerate(freqs):
            w=2*np.pi*f; P=np.zeros((9,6),complex)
            for k in range(6):
                z=np.exp(-1j*w*T*(5-k))
                P+=z*(kq*Js[:,F[f'hist{k}_arm_q_rel']][:,:6] + kqd*1j*w*Js[:,F[f'hist{k}_arm_qd']][:,:6]
                      + kerr*Js[:,F[f'hist{k}_err5']]@(-5*Jt) + ktv*1j*w*Js[:,F[f'hist{k}_tip_vel']]@Jt)
            B=kact*sum(np.exp(-1j*w*T*(10-i))*Js[:,F[f'act_hist{i}']] for i in range(10))
            out[s,fi]=np.linalg.solve(np.eye(9)-B, P)
    return out
fq=np.linspace(0.3,10,98)
def loop_eigs(Hs, Gd, T):
    # Hs [nS,nf,9,6]; Gd dict j->(a,b)
    G=np.stack([arx_freq(*Gd[j],fq,T) for j in range(6)],1)  # nf,6
    res=[]
    for fi in range(len(fq)):
        Hm=Hs[:,fi,:6,:].mean(0)*half[:,None]
        L=np.diag(G[fi])@Hm
        res.append(np.linalg.eigvals(L))
    return np.array(res)
def crossings(E):
    # report for each freq the eigenvalue closest to positive real axis: magnitude where |phase|<15deg
    out=[]
    for fi in range(len(fq)):
        for lam in E[fi]:
            if abs(np.angle(lam,deg=True))<12: out.append((fq[fi],abs(lam)))
    return out
idx_tg=np.arange(0,len(S_tg),5); idx_tr=np.arange(0,len(S_tr),8)
for kv in [1.0,0.7,0.5,0.3]:
    Htg=H_from_J(S_tg[idx_tg],J_tg[idx_tg],fq,0.0218,kqd=kv,ktv=kv)
    Htr=H_from_J(S_tr[idx_tr],J_tr[idx_tr],fq,0.02,kqd=kv,ktv=kv)
    Etg=loop_eigs(Htg,G_tg,0.0218); Etr=loop_eigs(Htr,G_tr,0.02)
    ctg=[(round(f,1),round(m,2)) for f,m in crossings(Etg) if f>1.5]; ctr=[(round(f,1),round(m,2)) for f,m in crossings(Etr) if f>1.5]
    print(f'kv={kv}: TARGET max|eig| {np.abs(Etg).max():.2f}; near-0-phase crossings (f,|lam|):', ctg[:8])
    print(f'        TRAIN  max|eig| {np.abs(Etr).max():.2f}; crossings:', ctr[:8])
```