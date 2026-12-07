HYPOTHESIS: the policy's relay-like feedback on velocities/accelerations of the redundant joints 0/2/4/5/6 becomes a slow large limit cycle in the half-gain target plant, contaminating a[7] (early close votes during descent, open votes during hold) and the wrist pose; the slower joint-1/3 descent velocity (0.71×) is additionally read as the pre-grasp slowdown.

The edit is saved and equivalent to the tested input transformation (max action difference 0.008); open-loop it removes the hold-phase open votes in every target episode (mean 0.22 → 0.01) and moves the first double close vote lower in most episodes, but in several recorded target descents (e.g. ep 4: −0.032, ep 14: −0.042) early votes persist. Since these recorded states still contain the consequences of the original dither (wrist pose, partially moving fingers), I need to know whether the residual votes are caused by such dither-induced state features (which would disappear in closed loop) or by something the edit does not address. I run the same-episode field-swap attribution for the residual votes under the edited network and inspect the time course of ep 14 and ep 4 under the edit.

```python
Wc=current_weights()
votesE=[]
for i in range(20):
    O=tg['obs'][i]; aE=policy_act(Wc,O)[:,7]
    for t in range(40,300):
        if O[t,56]>0.035 and aE[t]>0 and O[t,9]<-0.02: votesE.append((i,t))
print('residual early votes under edit (g2cz<-0.02):', len(votesE), 'episodes', sorted(set(i for i,_ in votesE)))
OE=np.array([tg['obs'][i,t] for (i,t) in votesE]); ME=[]
for (i,t) in votesE:
    o=tg['obs'][i,t]; Ot=tr['obs'][i][40:200]; cand=np.where(Ot[:,56]>0.035)[0]
    j=cand[np.argmin(np.linalg.norm(Ot[cand,7:10]-o[7:10],axis=1))]; ME.append(Ot[j])
ME=np.array(ME)
print('base a7 %.3f  matched train a7 (edited net) %.3f'%(policy_act(Wc,OE)[:,7].mean(), policy_act(Wc,ME)[:,7].mean()))
for f in fields:
    Oc=OE.copy(); Oc[:,OBS_FIELDS[f]]=ME[:,OBS_FIELDS[f]]
    r=policy_act(Wc,Oc)[:,7]; print('  %-20s mean a7 %.3f frac neg %.2f'%(f,r.mean(),(r<0).mean()))
print('eef_quat target votes mean', OE[:,48:52].mean(0).round(4), ' train matched', ME[:,48:52].mean(0).round(4))
print('eef_quat std over all train descent', S_tr_d[:,48:52].std(0).round(4))
for i in [14,4]:
    O=tg['obs'][i]; aE=policy_act(Wc,O)
    ts=[t for t in range(60,160,3)]
    print('ep',i); print('  g2cz', O[ts,9].round(3)); print('  a7 E', aE[ts,7].round(2)); print('  a7 o', tg['actions'][i][ts,7].round(2)); print('  grip', O[ts,56].round(3)); print('  eefq', O[ts,50].round(3))
```