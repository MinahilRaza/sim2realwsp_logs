HYPOTHESIS: The target delays each action by 2 control steps (with about 0.7× joint response), so the policy keeps correcting errors its two pending actions are already fixing. It overshoots and rings at 1.5–2.5 Hz in its high-gain directions, which misplaces the fingers and leaks into the gripper decision, giving early, high or off-centre grasps.

Run 63's robustness table separates the candidates. The original policy goes unstable if the dead time were 3 steps (ρ 1.02) or the plant 20% stronger (1.004/1.007). V1 (position anticipation) is stable everywhere but nearly marginal at 3-step delay (hold 0.998). V2 (position + pending velocity/acceleration) is well damped in every variant: worst oscillatory mode 0.979 at 3-step delay, 0.915 at gain 1.2, and no oscillatory hold mode at nominal. Uniform g = 0.75 sits in between and slows the slow mode. V2's cost is a larger behaviour change. Action direction cosine drops to about 0.96 even in the reach phase (V1: 0.994), hold magnitude to 0.75 (target) / 0.68 (training), and one map eigenvalue exceeds 1 (1.07). That points to off-diagonal mixing acting on large, saturated pre-activations. Before choosing, I'll inspect V2's off-diagonal structure and the amplified direction. I'll also evaluate a per-joint (diagonal) version of V2, a pure row rescaling, on the same robustness table and offline action check. If V2-diag keeps most of V2's damping with direction cosine ≥ 0.99, it is the best balance; if it loses most of the damping, the off-diagonal terms matter and I'll weigh full V2 against V1.

```python
np.set_printoptions(linewidth=200)
print("V2 map:\n",np.round(Mv,3))
X=Kq_avg@np.diag(P)+Kv_avg@np.diag(Pv)+Ka_avg@np.diag(Pa)
evx,evec=np.linalg.eig(X); i=np.argmax(evx.real)
print("max eig of X",np.round(evx[i],3)," eigvec",np.round(evec[:,i].real,2))
print("Kv_avg:\n",np.round(Kv_avg,2))
Mv_d=np.diag(np.diag(Mv)); Mv_d2=np.diag(1/(1-np.diag(X)))
print("V2-diag (diag of inverse)",np.round(np.diag(Mv_d),3)," V2-perjoint (1/(1-X_jj))",np.round(np.diag(Mv_d2),3))
for name,Mm in [('V2diag',Mv_d),('V2perjoint',Mv_d2)]:
    line=[name.ljust(10)]
    for pn,pm in plants.items():
        for ph,K in [('pre',Kpre),('hold',Khold)]:
            Kq,Kv,Ka=K
            K2=tuple(np.vstack([Mm@k[:7],k[7:]]) for k in (Kq,Kv,Ka))
            rho,top=closed_loop(K2,pm); osc=[m for m in top if m[1]>0.5]
            line.append(f"{pn}/{ph}: {rho:.3f} osc{(round(osc[0][0],3),osc[0][1]) if osc else '-'}")
    print(" | ".join(line))
    Wt=dict(Worig); W2t=W0r.copy(); b2t=b0r.copy(); W2t[:7]=Mm@W0r[:7]; b2t[:7]=Mm@b0r[:7]; Wt['W2']=W2t; Wt['b2']=b2t
    print(act_compare(tg,range(20),Wt)[['cos','norm_ratio','sat_new']].T.to_string())
```