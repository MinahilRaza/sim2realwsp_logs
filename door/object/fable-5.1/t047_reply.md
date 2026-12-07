HYPOTHESIS: The target handle joint has much higher resistance (no free wobble, 3–9 step lag at contact), and the policy — trained on a free handle — responds to the resulting state deviations by pushing far less (turn-phase push projection 0.48 vs 1.58 in training; joint 1 saturated 9% vs 84% of steps), so the handle stalls below the latch-release angle.

The turning-phase statistics confirm the weak-push picture quantitatively: in training the policy drives joints 0,1,3,5 hard (mean a = 0.74, 0.92, 0.75, 0.53) while in the target the same phase gets 0.19, 0.33, 0.29, 0.15. The forward pass reproduces recorded actions exactly, so counterfactuals are valid. Now I run group-swap counterfactuals: for each target turn-phase observation I take the matched training episode's observation at the nearest handle angle and replace one feature group at a time (and complementary: all-but-one), measuring how much of the push deficit each group explains. The groups that restore the push are the pathways whose target-induced deviations suppress the push; those are the candidates for a targeted input-side edit.

```python
groups = {'door_pos':slice(0,3),'handle_pos':slice(3,6),'hinge':slice(6,7),'d2e':slice(7,10),'h2e':slice(10,13),'handle_q':slice(13,14),
          'joint_pos+cs':np.r_[14:35],'joint_vel':slice(35,42),'joint_acc':slice(42,49),'eef_pos':slice(49,52),'eef_quat':slice(52,60),'gripper':slice(60,64)}
# build matched pairs: for each target turn-phase obs (ep e, step t), training obs of ep e at nearest handle angle within turn phase
pairs_tg=[]; pairs_tr=[]
for e in range(20):
    ttg=np.where(mtg[e])[0]; ttr=np.where(mtr[e])[0]
    if len(ttr)==0: continue
    htr=Otr[e,ttr,13]
    for t in ttg:
        j=ttr[np.argmin(np.abs(htr-Otg[e,t,13]))]
        pairs_tg.append(Otg[e,t]); pairs_tr.append(Otr[e,j])
Ptg=np.array(pairs_tg); Ptr=np.array(pairs_tr); print('pairs',len(Ptg))
base_tg=push(policy_act(W,Ptg)).mean(); base_tr=push(policy_act(W,Ptr)).mean()
print(f'push: target obs {base_tg:.2f} | matched train obs {base_tr:.2f}')
print('--- replace ONE group in target obs by train value ---')
for g,sl in groups.items():
    X=Ptg.copy(); X[:,sl]=Ptr[:,sl]; print(f'{g:14s} push {push(policy_act(W,X)).mean():.2f}')
print('--- replace ALL BUT one group (keep target value only for that group) ---')
for g,sl in groups.items():
    X=Ptr.copy(); X[:,sl]=Ptg[:,sl]; print(f'{g:14s} push {push(policy_act(W,X)).mean():.2f}')
# raw differences of the groups
print('mean |target-train| per group (normalised units):')
xn_tg=normalize(Ptg); xn_tr=normalize(Ptr)
for g,sl in groups.items(): print(f'{g:14s} {np.abs(xn_tg[:,sl]-xn_tr[:,sl]).mean():.2f}  signed mean {np.mean(xn_tg[:,sl]-xn_tr[:,sl],axis=0).round(2)}')
```