No single input group accounts for the weaker target actions. Replacing the gripper finger state restores most of joint 3 (0.31→0.67), `h2e` restores joints 0 and 1, and velocity or acceleration inputs do little. So the mismatch comes from the arm sitting in a different configuration relative to the handle, not from one misread sensor. Next I'll compare the geometry at matched handle angles (h between 0.4 and 0.6) in matched episodes. I'll look at `handle_to_eef` and finger opening, and at the first contact in both environments. This shows whether the target grasp or hooking pose differs, and whether the target handle simply needs more force.

```python
def at_angle(O, e, lo, hi, tmax=250):
    h=O[e,:tmax,13]; idx=np.where((h>=lo)&(h<hi))[0]
    return idx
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