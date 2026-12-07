HYPOTHESIS: the policy's high-gain velocity/acceleration feedback on the redundant joints becomes a slow limit cycle in the half-gain target plant and contaminates a[7]; part of the residual premature close votes may come from the wrist-orientation oscillation (eef_quat) that the same loops produce.

The attribution under edit A points to eef_quat/cube_quat/joint_vel/gripper_qvel, but matching against other episodes confounds this (the cube yaw differs), so I redo the attribution matching each target vote to the same-numbered training episode (identical cube pose), and quantify how the eef orientation at a given g2c height differs between environments (wrist oscillation). If eef_quat differences explain the remaining votes, the residual cause is still the slow wrist limit cycle (joints 4/6), and edit A alone would already suppress it in closed loop only if those loops are velocity-driven; the joint_acc swap evidence suggests acceleration feedback also participates, so I will also evaluate attenuating the joint_acc columns.

```python
rows=[]
for (i,t) in votesA:
    o=zero_v(tg['obs'][i,t:t+1])[0]
    Ot=zero_v(tr['obs'][i][40:200]); ok=tr['obs'][i][40:200,56]>0.035
    cand=np.where(ok)[0]
    j=cand[np.argmin(np.linalg.norm(Ot[cand,7:10]-o[7:10],axis=1))]
    rows.append((o,Ot[j]))
OA2=np.array([r[0] for r in rows]); MA2=np.array([r[1] for r in rows])
print('base a7 %.3f matched same-episode train a7 %.3f'%(policy_act(W,OA2)[:,7].mean(), policy_act(W,MA2)[:,7].mean()))
for f in fields:
    Oc=OA2.copy(); Oc[:,OBS_FIELDS[f]]=MA2[:,OBS_FIELDS[f]]
    r=policy_act(W,Oc)[:,7]; print('  %-20s mean a7 %.3f frac neg %.2f'%(f, r.mean(), (r<0).mean()))
print('mean |eef_quat diff| target-vs-train same ep', np.abs(OA2[:,48:52]-MA2[:,48:52]).mean(0).round(4))
print('mean |cube_quat diff|', np.abs(OA2[:,3:7]-MA2[:,3:7]).mean(0).round(4))
print('mean |g2c diff|', np.abs(OA2[:,7:10]-MA2[:,7:10]).mean(0).round(4))
print('mean joint_vel target votes', OA2[:,31:38].mean(0).round(3), 'train', MA2[:,31:38].mean(0).round(3))
print('mean gripper_qvel target', OA2[:,58:60].mean(0).round(4), 'train', MA2[:,58:60].mean(0).round(4))
# eef quat spread along descent at matched heights, all 20 eps
dq=[]
for i in range(20):
    for h in [-0.05,-0.04,-0.03,-0.02]:
        t1=t_at_height(tr,i,h); t2=t_at_height(tg,i,h)
        dq.append(tg['obs'][i,t2,48:52]-tr['obs'][i,t1,48:52])
dq=np.array(dq); print('eef_quat target-train at same height: mean', dq.mean(0).round(4), 'rms', np.sqrt((dq**2).mean(0)).round(4))
print('eef_quat std over train descent states', S_tr_d[:,48:52].std(0).round(4))
```