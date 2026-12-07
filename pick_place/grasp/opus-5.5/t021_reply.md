HYPOTHESIS: The target gripper's command ramp is ~3x slower, which delays both closing (lift starts before contact) and opening. The release delay is 19-23 steps in the target versus a median of 7 in training, so the carton is dropped ~13 steps (~14 cm of hand travel) later than the policy anticipates. That pushes it toward the far (-x) edge of the compartment, and out of it when the release command comes late (seeds 4, 17).

Release delay is very consistent: 7 steps (IQR 7-8) in training versus 17-23 in the target, with the hand moving ~11 mm/step at the command in both. In the target successes the release command comes at x≈0.08-0.12 m and the carton drops at x≈-0.005 to -0.056 m, inside but near the far edge. The two release failures commanded at x≈-0.04 to -0.06 m and dropped at x≈-0.16 to -0.17 m. So a robust fix must handle both ends of the gripper delay. Next I'll measure where training releases: carton position at the command and at actual opening, and the landing position. That gives the margin on the release side, and tells me whether shifting the release earlier by ~13 steps is the right target, or whether slowing or stopping the arm during release is safer.

```python
rtr['seed']=tr_seed[rtr.e.values]
mc=np.stack(rtr.milk_at_cmd.values); mo=np.stack([m for m in rtr.milk_at_open.values])
print('train release cmd milk x,y: median', np.median(mc[:,:2],0).round(3), 'p10',np.percentile(mc[:,:2],10,0).round(3),'p90',np.percentile(mc[:,:2],90,0).round(3))
print('train at open milk x,y: median', np.median(mo[:,:2],0).round(3), 'p10',np.percentile(mo[:,:2],10,0).round(3),'p90',np.percentile(mo[:,:2],90,0).round(3))
# final carton positions in train successes and target
fin_tr=O_tr[:,-1,7:10]; fin_tg=O_tg[:,-1,7:10]
print('train final xy successes median', np.median(fin_tr[tr['success'],:2],0).round(3), 'p10', np.percentile(fin_tr[tr['success'],:2],10,0).round(3),'p90', np.percentile(fin_tr[tr['success'],:2],90,0).round(3))
print('target final xy successes', fin_tg[tg['success'],:2].round(3))
# hand velocity direction at release cmd
vv=[]
for _,r in rtr.iterrows():
    e,t=r.e,r.rel_cmd; vv.append((O_tr[e,t,49:52]-O_tr[e,t-1,49:52])*1000)
print('train hand vel at cmd (mm/step) median', np.median(np.array(vv),0).round(1))
# hand velocity after release cmd over time in train
sp=[]
for _,r in rtr.iterrows():
    e,t=r.e,r.rel_cmd
    sp.append([np.linalg.norm(O_tr[e,min(t+k+1,499),49:52]-O_tr[e,min(t+k,499),49:52])*1000 for k in range(-5,25)])
print('train hand speed around release cmd (k=-5..24):', np.median(np.array(sp),0).round(1))
sp=[]
for _,r in rtg.iterrows():
    e,t=r.e,r.rel_cmd
    sp.append([np.linalg.norm(O_tg[e,min(t+k+1,499),49:52]-O_tg[e,min(t+k,499),49:52])*1000 for k in range(-5,25)])
print('target hand speed around release cmd:', np.median(np.array(sp),0).round(1))
```