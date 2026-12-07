HYPOTHESIS: The target handle couples much less to the arm's motion (higher resistance or a slipping contact), and in that unfamiliar state the policy's own arm pushes are about 3 times weaker than in training, so the handle never passes about 1 rad.

Run 13 showed the arm tracks its commands in both environments, with similar joint velocity per unit action. But in the h=0.5-1.0 window the target actions are about 3 times weaker, and the handle turns about 10 times less per unit of arm motion. I'll now check whether the few successful target episodes differ by initial door pose or by the stall-window gripper and arm behaviour. This tells me whether the cause is a specific geometry or a general weakness of the push.

```python
rows=[]
for e in range(20):
    o=O_tg[e,0]
    dp=o[0:3]; hp=o[3:6]; off=hp-dp
    yaw=np.arctan2(off[1],off[0])
    w=slice(90,150)
    rows.append((e, tg['success'][e], O_tg[e,:,6].max(), *dp, *off, yaw,
                 O_tg[e,w,60].mean(), np.abs(A_tg[e,w,:7]).mean(), A_tg[e,w,7].mean(), np.linalg.norm(O_tg[e,w,10:13],axis=1).mean(), O_tg[e,w,12].mean(), O_tg[e,w,11].mean()))
dfe=pd.DataFrame(rows,columns=['ep','succ','hgmax','dx','dy','dz','ox','oy','oz','yaw','grip90_150','absA','a7','dist','h2e_z','h2e_y'])
print(dfe.sort_values('hgmax',ascending=False).round(3).to_string())
print(dfe[['hgmax','dx','dy','ox','oy','yaw','grip90_150','absA','a7','dist','h2e_z','h2e_y']].corr()['hgmax'].round(2))
```