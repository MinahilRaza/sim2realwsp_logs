HYPOTHESIS: Near the goal the policy's closed loop (action → arm motion → observed q, qd, tip_vel, err → action) has a ~5 Hz instability. The policy reacts to joint and fingertip velocity with a very high gain (≈0.19 normalized action per rad/s on wr1, i.e. ~16 rad of command per rad of motion at 5 Hz). In training the reference generator's acceleration limit caps the resulting dither at ±0.01 rad. On the robot the `predict(0.2)` path passes ~5× more motion at that amplitude and adds ~0.16 s of lag, so the loop grows into a large limit cycle.

The plant-ratio measurement on the robot gives a consistent picture: at 4.2–5 Hz the measured joints follow θ_des with gain 0.05–0.2 and a lag of ~280° (≈0.16 s). The joint motion is ~0.06× the commanded wr1 swing, so for a sustained cycle the policy's own gain from wr1 motion back to wr1 command must be ~16. That matches the velocity-input sensitivity found before (0.19/(rad/s) × 2.88 rad × ω≈30 rad/s). Training's ratios are noisy because the dither there is tiny. Next I will build the policy's linearized frequency response H(ω) from joint motion to joint command, using finite-difference Jacobians at hold states and the FK Jacobian (re-implemented from the wrapper code). I will split it into pathways: q, qd, err5, tip_vel, and the action-history recursion. This shows which pathway carries the 5 Hz gain and with which sign. If the qd/tip_vel pathways dominate H at 5 Hz while q and err dominate at low frequency, a velocity-pathway edit can stabilise the loop without changing where the arm settles.

```python
ORIG = np.array([(0.292,0,0.188),(0,0,0),(0.3385,0,0),(0.40330,0,0.0750),(0,0,0),(0,0,0),(0.11745,0,0.014820)])
AX=(2,1,1,0,1,0,1); TIP=np.array([0.104684,0,-0.053345]); DEF=np.array([0.0,-3.14,3.06,0,0,0,0])
def rot(a,ax):
    c,s=np.cos(a),np.sin(a)
    return [np.array([[1,0,0],[0,c,-s],[0,s,c]]),np.array([[c,0,s],[0,1,0],[-s,0,c]]),np.array([[c,-s,0],[s,c,0],[0,0,1]])][ax]
def fk(q7):
    R=np.eye(3); p=np.zeros(3); P=[]; A=[]
    for i,ax in enumerate(AX):
        p=p+R@ORIG[i]; P.append(p.copy()); A.append(R[:,ax].copy()); R=R@rot(q7[i],ax)
    p=p+R@TIP
    J=np.stack([np.cross(A[i],p-P[i]) for i in range(7)],1)
    return p,J
# check fk vs obs
o=tg['obs'][1,100]; q7=o[F['hist5_arm_q_rel']]+DEF; p,_=fk(q7)
print('fk check', p, o[F['hist5_target_b']]-o[F['hist5_err5']]/5)
def policy_H(S, Jall, freqs, T=0.02, paths=('q','qd','err','tv')):
    # returns H [nS, nf, 9, 6] (normalized action per rad of joint motion), and per-path open (no act recursion) parts
    nS=S.shape[0]; out=np.zeros((nS,len(freqs),9,6),complex); parts={p:np.zeros((nS,len(freqs),9,6),complex) for p in paths}
    for s in range(nS):
        q7=S[s,F['hist5_arm_q_rel']]+DEF; _,Jt=fk(q7); Jt=Jt[:,:6]
        Js=Jall[s]
        for fi,f in enumerate(freqs):
            w=2*np.pi*f; P=np.zeros((9,6),complex)
            for k in range(6):
                z=np.exp(-1j*w*T*(5-k))
                c={'q':Js[:,F[f'hist{k}_arm_q_rel']][:,:6],
                   'qd':Js[:,F[f'hist{k}_arm_qd']][:,:6]*1j*w,
                   'err':Js[:,F[f'hist{k}_err5']]@(-5*Jt),
                   'tv':Js[:,F[f'hist{k}_tip_vel']]@Jt*1j*w}
                for p_ in paths:
                    parts[p_][s,fi]+=z*c[p_]; P+=z*c[p_]
            B=sum(np.exp(-1j*w*T*(10-i))*Js[:,F[f'act_hist{i}']] for i in range(10))
            out[s,fi]=np.linalg.solve(np.eye(9)-B, P)
    return out, parts
freqs=np.array([0.5,1,2,3,4,4.5,5,6,8])
H_tg, parts_tg = policy_H(S_tg[::6], J_tg[::6], freqs, T=0.0218)
Hm=H_tg.mean(0); 
for fi,f in enumerate(freqs):
    d=np.array([Hm[fi,j,j]*half[j] for j in range(6)])
    print(f"{f:4.1f}Hz diag H*half |.|", np.round(np.abs(d),2), ' phase', np.round(np.angle(d,deg=True)))
for p_ in parts_tg:
    Pm=parts_tg[p_].mean(0)
    print(p_, 'at 5Hz diag |.|*half', np.round([np.abs(Pm[6,j,j])*half[j] for j in range(6)],2), ' at 1Hz', np.round([np.abs(Pm[1,j,j])*half[j] for j in range(6)],2))
```