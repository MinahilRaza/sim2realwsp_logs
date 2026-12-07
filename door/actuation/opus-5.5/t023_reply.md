HYPOTHESIS: The target's 2-step action latency plus half-stiffness servo leaves the policy's fast feedback loops lightly damped. Restoring full torque (×2 output) destabilizes them even if the velocity/acc feedback is halved, because the delayed position feedback (period ~14) then also loses its margin.

The extended model shows that with c=2, reducing velocity/acc input gain to 0.25–0.5 moves the dominant mode to a slower period (14–16) but keeps |λ|≈1.0 in the turn phase. So position-dependent feedback at doubled gain is also delay-limited. Adding position anticipation q+τ·v made things worse (it adds more delayed velocity feedback). The configuration that recovers training-like damping (|λ|≈0.79) is c=1 with velocity/acc inputs at 0.5. That model treats h2e/door_to_eef as moving with −J·dq, which overstates position feedback during contact, when the handle moves with the eef. I'll decompose the position Jacobian into its sources (joint angle/trig, eef_pos, handle/door-relative, quaternions) and recompute the c=2 case without the relative-position terms. I'll also map a finer grid of output gain c (1–2) against velocity/acc scale α (0.35–1) for both turn and reach states, to see the stability frontier and how much torque compensation the delay allows.

```python
def policy_jac_parts(W,X,ph='turn',dq=1e-3):
    J_pos,_=KJ[ph]['eef_pos']; J_q,_=KJ[ph]['eef_quat']; J_qs,_=KJ[ph]['eef_quat_site']
    base=policy_forward(W,X)[5]; unsat=(np.abs(base)<1).astype(float)
    parts={k:np.zeros((len(X),8,7)) for k in ['joint','eef','rel','quat']}
    for j in range(7):
        q=X[:,14+j]
        for k in parts:
            Xp=X.copy()
            if k=='joint': Xp[:,14+j]+=dq; Xp[:,21+j]=np.cos(q+dq); Xp[:,28+j]=np.sin(q+dq)
            if k=='eef': Xp[:,49:52]+=J_pos[:,j]*dq
            if k=='rel': Xp[:,10:13]-=J_pos[:,j]*dq; Xp[:,7:10]-=J_pos[:,j]*dq
            if k=='quat': Xp[:,52:56]+=J_q[:,j]*dq; Xp[:,56:60]+=J_qs[:,j]*dq
            parts[k][:,:,j]=(policy_forward(W,Xp)[5]-base)/dq*unsat
    return parts
P=policy_jac_parts(Wo,Xs)
for k,v in P.items(): print(k,'mean |diag|',np.abs(np.einsum('nii->ni',v[:,:7,:7])).mean(0).round(2),' fro',np.sqrt((v[:,:7]**2).sum((1,2))).mean().round(2))
Kq_norel=P['joint']+P['eef']+P['quat']
print('c=2 a=0.5 without rel terms:',summarize2(closed_loop_eigs2(Kq_norel,Kv,Ka,25,10,2,2,0.5,0.5)))
print('c=1 a=1 without rel terms:',summarize2(closed_loop_eigs2(Kq_norel,Kv,Ka,25,10,2,1,1,1)))
rows=[]
for c in [1.0,1.25,1.5,1.75,2.0]:
    for a in [0.35,0.5,0.7,1.0]:
        s=summarize2(closed_loop_eigs2(Kq,Kv,Ka,25,10,2,c,a,a)); s2=summarize2(closed_loop_eigs2(Kq_r,Kv_r,Ka_r,25,10,2,c,a,a))
        rows.append(dict(c=c,a=a,turn_med=s['fast_med'],turn_p90=s['fast_p90'],per=s['period_med'],reach_med=s2['fast_med'],reach_p90=s2['fast_p90']))
print(pd.DataFrame(rows).pivot(index='c',columns='a',values='turn_med')); print(pd.DataFrame(rows).pivot(index='c',columns='a',values='reach_med'))
print(pd.DataFrame(rows).pivot(index='c',columns='a',values='turn_p90'))
print('training reference turn',summarize2(closed_loop_eigs2(Kq,Kv,Ka,50,14.14,0)),'reach',summarize2(closed_loop_eigs2(Kq_r,Kv_r,Ka_r,50,14.14,0)))
```