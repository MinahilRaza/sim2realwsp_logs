HYPOTHESIS: failures are decided by grasp geometry at closing (large x offset of the cube along the pad width, hand too high relative to the cube centre), and a heavier cube makes such grasps fail; the policy closes the gripper before its x/z approach has converged.

Chatter amplitude is nearly identical across episodes and between environments (0.94 vs 0.96), so it cannot explain a difference, and it shows no correlation with creep; I'll drop it as the main cause. The one clear systematic fact is that drops follow large x offsets (-14 mm vs -5.5 mm) and that creep is about 1.6 times faster in the target. Next I'll look at how g2c x and z evolve during the approach and when the gripper closes, to see whether x is still converging at closing time (which would mean the policy is closing too early) and what the policy's x-approach set point is.

```python
np.set_printoptions(linewidth=200, suppress=True)
# approach trajectories of g2c (mm) and first-close time for several train eps
def first_close(a7, t_min=40):
    return t_min + int(np.argmax(a7[t_min:]>0.3))
sel = [0,1,2,3,4,5,7,9,12,14]
print('ep: tclose | g2c x(mm) at t=40,60,70,80,tclose,+10 | g2c z(mm) same | eef speed at close')
for e in sel:
    o=O_tr[e]; tc = first_close(A_tr[e,:,7])
    ts=[40,60,70,80,tc,tc+10]
    print(e, tc, '| x', (o[ts,7]*1000).round(0), '| z', (o[ts,9]*1000).round(0), '| y', (o[ts,8]*1000).round(0))
# across all 100 train eps: relation between x/z at close time and drops/outcome
rows=[]
for e in range(100):
    o=tr['obs'][e]; tc=first_close(tr['actions'][e,:,7])
    s=tr['is_success'][e].astype(int)
    rows.append(dict(ep=e, tc=tc, x_c=o[tc,7]*1000, y_c=o[tc,8]*1000, z_c=o[tc,9]*1000, x_c10=o[tc+10,7]*1000, z_c10=o[tc+10,9]*1000, succ=int(tr['success'][e]), drops=int(((s[:-1]==1)&(s[1:]==0)).sum()), late_lift=int(np.argmax(s)>140) if s.any() else 1))
C = pd.DataFrame(rows)
print(C[['tc','x_c','z_c','x_c10','z_c10']].describe().round(1).loc[['mean','std','min','50%','max']])
C['bad']=(C.drops>0)|(C.late_lift==1)|(C.succ==0)
print(C.groupby('bad')[['tc','x_c','y_c','z_c','x_c10','z_c10']].mean().round(1), C.bad.sum())
```