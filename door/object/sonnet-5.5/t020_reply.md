HYPOTHESIS: The target handle resists turning more than the training handle, so the policy's push stalls the handle near 0.9 rad and the policy never reaches its pull phase.

Run 10 showed no single input group restores the training-level actions. The weaker pushes come from the arm and gripper state being different in the target. I'll now compare the grasp geometry at matched handle angles (0.4-0.6 rad). That covers `handle_to_eef`, finger opening, joint velocities, and how many steps the handle spends in that range. If the target arm is in a different pose or moves much more slowly through that range, it shows the extra resistance directly.

```python
def at_angle(O, e, lo, hi, tmax=250):
    h=O[e,:tmax,13]; return np.where((h>=lo)&(h<hi))[0]
rows=[]
for e in range(20):
    for tag,O in [('TR',O_tr),('TG',O_tg)]:
        idx=at_angle(O,e,0.4,0.6)
        if len(idx)==0: continue
        t=idx[0]
        rows.append((e,tag,t,len(idx),*O[e,t,10:13],O[e,t,60],O[e,t,61],*np.round(O[e,t,35:42],2)[:4]))
df=pd.DataFrame(rows,columns=['ep','env','t','nsteps','h2e_x','h2e_y','h2e_z','g1','g2','v0','v1','v2','v3'])
print(df.round(3).to_string())
print(df.groupby('env')[['t','nsteps','h2e_x','h2e_y','h2e_z','g1','g2']].mean().round(3))
```