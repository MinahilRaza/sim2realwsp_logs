The arm is not blocked in either environment. Joint velocity per unit action is about 0.09-0.25 rad/s per unit in both, close to the free-motion rate, so the arm tracks its commands. In the h=0.5-1.0 window the target actions are about 3 times weaker (a1 0.32 against 0.99) and the handle turns about 10 times less per unit of arm motion (0.0044 against 0.041 rad/step per rad/s). So there are two effects. The handle couples much less to the arm's motion (slip, a stiffer handle, or a different contact), and the policy, sitting in an unfamiliar state, commands weak pushes. Next I'll check whether the three successful target episodes differ by initial configuration (door pose), and what separates them from the failures in the stall window. This tells me whether the fix must be broad or can rely on specific geometry.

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