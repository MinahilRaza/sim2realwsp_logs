HYPOTHESIS: the targeted gain reduction on joints 0, 2, 4, 5, 6 (factor 0.6) removes the delay-induced oscillatory mode in every phase. The edited network's own Jacobians confirm this: approach 1.026 → 0.885 and hold 0.99 → 0.963 at kp 25, and 1.081 → 0.934 and 1.08 → 0.967 at kp 35.

The loop model needs one more validation before I trust it for choosing the edit: does it reproduce the recorded joint-velocity amplitudes? Driving the hold-phase loop with white disturbance on the applied action, the predicted velocity std ratio target/train per joint should resemble the recorded ratios (observed: 1.27, 0.97, 0.96, 0.82, 1.9, 1.07, 1.7 for joints 0–6). I'll then use the same calculation to predict the effect of the edit on the target's joint-velocity amplitude.

```python
from scipy.linalg import solve_discrete_lyapunov
def vel_std_pred(Kq,Kv,Ka,kp,delay,gvec=np.ones(7)):
    # disturbance added to the applied action A_t (white, unit var per joint): build loop with extra input
    om=np.sqrt(kp); n=7; T=0.05
    Mx=build_loop_v(Kq,Kv,Ka,om,delay,np.array(gvec,float))
    # input matrix: disturbance d_t added to A_t -> effect on next state = column response of plant; obtain by finite difference on the step map
    # A_t enters via x0=-0.05*A: q' += 0.05*dA + c(1+wT)(-0.05)dA ; v' = c*(-w^2 T)(-0.05 dA) ; acc' = -w^2 xT' -2w vT'
    c=np.exp(-om*T); I=np.eye(n); N=Mx.shape[0]; B=np.zeros((N,n))
    dxT=c*(1+om*T)*(-0.05)*I; dvT=c*(-om**2*T)*(-0.05)*I
    B[0:n]=0.05*I+dxT; B[n:2*n]=dvT; B[2*n:3*n]=-om**2*dxT-2*om*dvT
    if np.max(np.abs(np.linalg.eigvals(Mx)))>=0.9999: return None
    P=solve_discrete_lyapunov(Mx,B@B.T)
    return np.sqrt(np.diag(P)[n:2*n])
Ktr=K_from("hold_tr"); Ktg=K_from("hold_tg")
s_tr=vel_std_pred(*Ktr,50,0); s_tg=vel_std_pred(*Ktg,25,2)
print("predicted v-std, hold: train env",None if s_tr is None else s_tr.round(3),"target env",None if s_tg is None else s_tg.round(3))
if s_tr is not None and s_tg is not None: print("predicted ratio target/train per joint:",(s_tg/s_tr).round(2)); print("observed  ratio (hold-phase-like t>=150):",(O_tg[:,150:,31:38].std(1).mean(0)/O_tr[:,150:,31:38].std(1).mean(0)).round(2))
# effect of edit (target env), using EDITED-network jacobians for hold phase
def Ks_W(W,phase):
    S=sub_states[phase]; Jp=jac_obs_W(W,S,list(pos_idx))
    return (Mmaps[phase].T@Jp)[:,:7].T, jac_obs_W(W,S,list(range(31,38)))[:,:7].T, jac_obs_W(W,S,list(range(38,45)))[:,:7].T
for nm in ("orig","A:[.6,1,.6,1,.6,.6,.6]","uniform0.6"):
    W=make_W(np.array(cand_g[nm],float)); K3=Ks_W(W,"hold")
    for kp in (25,30):
        s=vel_std_pred(*K3,kp,2); print(f"{nm:24s} kp{kp} predicted v-std (target env, hold):",None if s is None else s.round(3))
```