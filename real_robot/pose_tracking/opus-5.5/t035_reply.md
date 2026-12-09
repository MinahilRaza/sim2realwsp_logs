HYPOTHESIS: The near-goal 4–5 Hz oscillation on the robot is driven by the policy's velocity read-outs (joint velocities and fingertip velocity, plus the rattling gripper velocity f1x qd). Their high-frequency loop gain is too large for the robot's command path (`predict(0.2)` passing ~80% of the filtered target directly, sampled at ~9.2 Hz near the policy's natural 5 Hz dither).

Linearising at calm training hold states instead of the robot's oscillating states gives a slightly lower robot loop eigenvalue (original 0.94 at 5.6 Hz vs 1.13 at 4.9 Hz). The original policy is therefore marginal even when calm, and becomes unstable as the oscillation builds. The velocity edit lowers both estimates proportionally:

| κ | Robot loop, calm-state H | Robot loop, oscillating-state H |
|---|---|---|
| 0.6 | 0.57 | 0.71 |
| 0.5 | 0.47 | 0.60 |

The low band stays at ≈0.38. To compare a fundamentally different fix, I will now evaluate alternative B analytically in the same loop model: an explicit output low-pass, a_t = (1−β)·f(x_t) + β·a_{t−1}. This emulates in the network the smoothing the training reference generator provided. It would have to be written into repurposed pass-through units, a fallback-type edit. I will compute its loop eigenvalues on robot and training plants for β = 0.3, 0.5, 0.7, using the policy's own action-history recursion with the filtered actions. If B needs a large β to reach margins comparable to A, it will add a lot of lag to the approach, which would favour A.

```python
def H_lowpass(S, Jall, freqs, T, beta):
    nS=S.shape[0]; out=np.zeros((nS,len(freqs),9,6),complex)
    for s in range(nS):
        q7=S[s,F['hist5_arm_q_rel']]+DEF; _,Jt=fk(q7); Jt=Jt[:,:6]; Js=Jall[s]
        for fi,f in enumerate(freqs):
            w=2*np.pi*f; P=np.zeros((9,6),complex)
            for k in range(6):
                z=np.exp(-1j*w*T*(5-k))
                P+=z*(Js[:,F[f'hist{k}_arm_q_rel']][:,:6] + 1j*w*Js[:,F[f'hist{k}_arm_qd']][:,:6]
                      + Js[:,F[f'hist{k}_err5']]@(-5*Jt) + 1j*w*Js[:,F[f'hist{k}_tip_vel']]@Jt)
            B=sum(np.exp(-1j*w*T*(10-i))*Js[:,F[f'act_hist{i}']] for i in range(10))
            Mlp=np.diag([beta]*6+[0]*3)*np.exp(-1j*w*T)   # only arm outputs filtered
            Kf=np.diag([1-beta]*6+[1]*3)
            out[s,fi]=np.linalg.solve(np.eye(9)-Mlp-Kf@B, Kf@P)
    return out
for beta in [0.3,0.5,0.7]:
    Et=loop_eigs(H_lowpass(S_tg[idx_tg],J_tg[idx_tg],fq,0.0218,beta),G_tg,0.0218)
    Ec=loop_eigs(H_lowpass(S_tr[idx_tr],J_tr[idx_tr],fq,0.0218,beta),G_tg,0.0218)
    Er=loop_eigs(H_lowpass(S_tr[idx_tr],J_tr[idx_tr],fq,0.02,beta),G_tr,0.02)
    print(f'beta={beta}: robot loop (osc H) {crossing_summary(Et,1.5,10)[0]:.2f}@{crossing_summary(Et,1.5,10)[1]:.1f} low {crossing_summary(Et,0.3,1.5)[0]:.2f} | robot (calm H) {crossing_summary(Ec,1.5,10)[0]:.2f} low {crossing_summary(Ec,0.3,1.5)[0]:.2f} | train {crossing_summary(Er,1.5,10)[0]:.2f} low {crossing_summary(Er,0.3,1.5)[0]:.2f}')
```