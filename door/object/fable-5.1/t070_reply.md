HYPOTHESIS: The target handle resists turning so at contact it does not yield under the descending gripper; the fingers (~3.3 cm open) land on top of the ~6.8 cm-wide handle instead of straddling it, the policy then issues sign-neutral a7 so the fingers never admit the handle, and the eef — pushing on top of a resisting handle — is shoved toward the robot and slides off before the latch releases.

The gripper is well described by an integrated command (speed 0.2/step, saturating after 5 same-sign steps) with a 3-step finger lag (fit error 0.4 mm), and the residual non-open commands under H4 occur only in late post-slip states (t≈330, fingers already shut, eef 2.4 cm below the lever) that the fix is meant to prevent. Using this model I now predict, on the recorded target observations up to contact, the finger opening at t=45/50/55 under the original policy and under H1–H4, to choose the weakest shift that gets the fingers fully open (≥0.038) by the time the eef reaches the handle, while also reporting how much earlier than in training the fingers would open (the clock side-effect).

```python
def predict_grip(Wx, O, A_rec, e, T=60):
    a7=policy_act(Wx,O[e,:T])[:,7]
    return sim_gripper(a7,s,lam,O[e,0,60],0.0), a7
variants_H={'orig':W,'H1':dict(W,**make_H(0.5,0)),'H2':dict(W,**make_H(0.7,0)),'H3':dict(W,**make_H(0.5,0.3)),'H4':dict(W,**make_H(0.8,0.3))}
print('TARGET: predicted grip at t=45/50/55 (model on recorded obs) | first t with grip>=0.038')
for lab,Wx in variants_H.items():
    g45=[];g50=[];g55=[];tf=[]
    for e in range(20):
        q,_=predict_grip(Wx,Otg,Atg,e); g45.append(q[44]); g50.append(q[49]); g55.append(q[54]); tf.append(int(np.argmax(q>=0.038)) if (q>=0.038).any() else 99)
    print(f'{lab:5s} grip45 {np.mean(g45):.3f} grip50 {np.mean(g50):.3f} grip55 {np.mean(g55):.3f} | t_full median {np.median(tf):.0f} range {min(tf)}-{max(tf)}')
print('actual target grip at t=45/50/55:', Otg[:,44,60].mean().round(3), Otg[:,49,60].mean().round(3), Otg[:,54,60].mean().round(3))
print('TRAIN (first 20): same')
for lab,Wx in variants_H.items():
    tf=[]; g45=[]
    for e in range(20):
        q,_=predict_grip(Wx,Otr,Atr,e); tf.append(int(np.argmax(q>=0.038)) if (q>=0.038).any() else 99); g45.append(q[44])
    print(f'{lab:5s} grip45 {np.mean(g45):.3f} | t_full median {np.median(tf):.0f} range {min(tf)}-{max(tf)}')
print('actual train grip at t=45:', Otr[:20,44,60].mean().round(3), ' contact time (d<0.035) median train', np.median([np.argmax(D_tr[e]<0.035) for e in range(20)]), 'target', np.median([np.argmax(D_tg[e]<0.035) for e in range(20)]))
# when does the opening start under each variant (first t with a7<0 for 3 consecutive steps after t=25)
for lab,Wx in variants_H.items():
    st=[]
    for e in range(20):
        a7=policy_act(Wx,Otr[e,:60])[:,7]; neg=(a7<0).astype(int); run=np.convolve(neg,np.ones(3),'valid'); idx=np.where(run[25:]==3)[0]; st.append(idx[0]+25 if len(idx) else 99)
    print(f'{lab}: train opening start (3 consecutive a7<0) median t={np.median(st):.0f}, dist at start median {np.median([D_tr[e,t] for e,t in zip(range(20),st) if t<99]):.3f}')
```