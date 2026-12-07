HYPOTHESIS: The target delays each action by 2 control steps (with about 0.7× joint response), so the policy keeps correcting errors its two pending actions are already fixing. It overshoots and rings at 1.5–2.5 Hz in its high-gain directions, which misplaces the fingers and leaks into the gripper decision, giving early, high or off-centre grasps.

Candidate 1 (position-only anticipation) is saved and backed up. The fuller anticipation variant V2 also accounts for the velocity and acceleration the pending actions will have built by the time a[t] takes effect (P_v ≈ 0.07 rad/s per unit). In the model it damps more strongly: no oscillatory mode remains among the top six in the target hold loop, and gripper low-frequency fluctuation falls to 2.07 (pre) and 3.33 (hold), at or below the training levels of 1.8 and 4.9. The slow mode and the training loop are unchanged. But V2 is much more aggressive. Its diagonal factors go down to 0.48 (joint 2), and one map eigenvalue is 1.07, so one direction is slightly amplified. To compare V1 and V2 for robustness rather than nominal fit, I'll test both against plausible plant variations: the target ARX with 1-step and 3-step dead time, and gains ×0.8/×1.2. I'll also compare V2's action changes on recorded states. The more robust candidate keeps all perturbed target loops well damped without destabilising any; if V2 breaks under a 1-step or 3-step delay while V1 doesn't, V1 is the safer submission.

```python
def shift_model(m, s):
    al,be,r2=m; be2=np.zeros_like(be)
    for L in range(len(be)):
        if 0<=L-s<len(be): be2[L]=be[L-s]
    return (al,be2,r2)
def scale_model(m,k): al,be,r2=m; return (al,be*k,r2)
plants={'tg':mtg,'tg_delay1':[shift_model(m,-1) for m in mtg],'tg_delay3':[shift_model(m,1) for m in mtg],
        'tg_gain0.8':[scale_model(m,0.8) for m in mtg],'tg_gain1.2':[scale_model(m,1.2) for m in mtg],'train':mtr}
for name,Mm in [('orig',np.eye(7)),('V1',Msm2),('V2',Mv),('g0.75',0.75*np.eye(7))]:
    line=[name.ljust(5)]
    for pn,pm in plants.items():
        for ph,K in [('pre',Kpre),('hold',Khold)]:
            Kq,Kv,Ka=K
            K2=tuple(np.vstack([Mm@k[:7],k[7:]]) for k in (Kq,Kv,Ka))
            rho,top=closed_loop(K2,pm)
            osc=[m for m in top if m[1]>0.5]
            line.append(f"{pn}/{ph}: {rho:.3f} osc{(round(osc[0][0],3),osc[0][1]) if osc else '-'}")
    print(" | ".join(line))
print("V2 offline action comparison:")
W2v=W0r.copy(); b2v=b0r.copy(); W2v[:7]=Mv@W0r[:7]; b2v[:7]=Mv@b0r[:7]
Wv=dict(current_weights()); Wv['W2']=W2v; Wv['b2']=b2v
Worig=dict(current_weights()); Worig['W2']=W0r; Worig['b2']=b0r
W=Worig
print(" TARGET"); print(act_compare(tg,range(20),Wv).to_string())
print(" TRAIN"); print(act_compare(tr,range(100),Wv).to_string())
```