HYPOTHESIS: the policy's saturated velocity/acceleration feedback on the redundant joints becomes a slow limit cycle in the half-gain target plant and contaminates a[7]; zeroing the dither velocities removes the hold-phase open votes (target 22%→1%) but part of the premature close votes during descent remains and must come from another high-gain input (likely joint_acc).

Edit A fixes the hold phase almost completely in the open-loop check (open-vote fraction 0.223→0.012 in target, 0.19→0.14 in training) but shifts the first premature close votes only slightly (−0.0219→−0.0203 vs training −0.009), and joint_acc turns out to be the main driver of the still-saturated a[4]/a[6] in the target hold. So I now repeat the field-swap attribution for the premature close votes (g2c_z < −0.015) with edit A applied to both the target state and its matched training state, and look at the joint_acc statistics in both environments during descent. If joint_acc explains the remaining premature votes, the edit should also attenuate the acceleration inputs (whose statistics changed: 0.45× magnitude plus different pattern), which the policy has no legitimate need for.

```python
votesA=[]
for i in range(20):
    O=tg['obs'][i]; aA=policy_act(W,zero_v(O))[:,7]
    for t in range(40,300):
        if O[t,56]>0.035 and aA[t]>0 and O[t,9]<-0.015: votesA.append((i,t))
print('n votes under A', len(votesA), 'episodes', sorted(set(i for i,_ in votesA)))
OA=zero_v(np.array([tg['obs'][i,t] for (i,t) in votesA]))
poolA=zero_v(pool_obs)   # train approach states with a7<0 originally
MA=[]
for o in OA:
    j=np.argmin(np.linalg.norm(poolA[:,7:10]-o[7:10],axis=1)); MA.append(poolA[j])
MA=np.array(MA)
print('base a7 %.3f matched train a7 %.3f'%(policy_act(W,OA)[:,7].mean(), policy_act(W,MA)[:,7].mean()))
for f in fields:
    Oc=OA.copy(); Oc[:,OBS_FIELDS[f]]=MA[:,OBS_FIELDS[f]]
    r=policy_act(W,Oc)[:,7]; print('  %-20s mean a7 %.3f frac neg %.2f'%(f, r.mean(), (r<0).mean()))
# per-joint acc swap and sensitivity
for j in range(7):
    Oc=OA.copy(); Oc[:,38+j]=MA[:,38+j]; r=policy_act(W,Oc)[:,7]
    print('  swap acc joint %d: mean a7 %.3f frac neg %.2f'%(j, r.mean(), (r<0).mean()))
print('mean acc at votes (target)', OA[:,38:45].mean(0).round(3), ' matched train', MA[:,38:45].mean(0).round(3))
print('std acc descent: train', S_tr_d[:,38:45].std(0).round(3), 'target', S_tg_d[:,38:45].std(0).round(3))
print('std acc hold: train', S_tr_h[:,38:45].std(0).round(3), 'target', S_tg_h[:,38:45].std(0).round(3))
```