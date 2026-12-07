HYPOTHESIS: in the target the gripper fingers stay fully open (0.040) during the turn/pull phases while the policy's learned strategy relies on a partially closed gripper hooking the handle; the question is whether the policy commands "open" there (observation-driven) or commands "close" but the fingers are blocked by a different handle geometry.

In target successes the gripper opening after door-open is 0.040 (fully open, std 0.001) in 17/18 episodes, versus 0.024±0.006 in training, and the hand sits further from the handle (0.035 vs 0.029 m). I'll now check the gripper action the policy issues in the target during the turn and pull phases, and the finger response: if a7 is strongly positive (close) while g stays at 0.040, the fingers are physically blocked — pointing to a thicker/different handle or a changed gripper range; if a7 is negative, the policy chooses to open, and I must find which inputs drive that.

```python
def gripper_phase(O,A,label):
    rows=[]
    for e in range(O.shape[0]):
        hq=O[e,:,13]; hz=O[e,:,6]
        turning=(np.abs(hq)>0.2)&(np.abs(hq)<1.4)
        pulling=(hz>0.05)&(hz<0.3)
        for name,m in [('turn',turning),('pull',pulling)]:
            if m.sum()>3:
                rows.append((label,e,name,A[e,m,7].mean(),O[e,m,60].mean(),(A[e,m,7]>0.5).mean(),((A[e,m,7]>0.5)&(O[e,m,60]>0.038)).mean()))
    return pd.DataFrame(rows,columns=['env','ep','phase','a7_mean','g_mean','frac_close_cmd','frac_close_cmd_but_open'])
G=pd.concat([gripper_phase(tr['obs'],tr['actions'],'train'),gripper_phase(tg['obs'],tg['actions'],'target')])
print(G.groupby(['env','phase'])[['a7_mean','g_mean','frac_close_cmd','frac_close_cmd_but_open']].mean().round(3))
# gripper response conditioned on g>0.038 and a7>0.5
for O,A,lab_ in [(tr['obs'],tr['actions'],'train'),(tg['obs'],tg['actions'],'target')]:
    g=O[:,:-1,60]; a=A[:,:-1,7]; dg=O[:,1:,60]-g
    m=(g>0.038)&(a>0.5)
    print(lab_, "close cmd while open: n=",m.sum(), "mean dg", dg[m].mean().round(5), " | open cmd (a<-0.5) while closed g<0.005: n=",((g<0.005)&(a<-0.5)).sum(), "mean dg", dg[(g<0.005)&(a<-0.5)].mean().round(5))
```