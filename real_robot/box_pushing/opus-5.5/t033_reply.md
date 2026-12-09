HYPOTHESIS: The main target difference is the ±0.15 per-component velocity cap, which distorts command direction, plus a longer base lag; Fix A (+B) addresses the first. The approach comparison reveals a further symptom: in several target rollouts the box is already pushed 0.2-0.4 m before the forearm first comes near it. Some uncontrolled contact happens during the approach, which may stem from the distorted or lagging motion.

For the same starts, the first-contact geometry is similar in about half of the rollouts (1, 2, 6, 9, 10, 13, 14) and clearly different in others (0, 4, 5, 8, 12). In targets 0, 4, 5, 11 and 15 the box was moved 0.14-0.38 m before near_box first held, while in training it hardly moved (0.00-0.01, except where training also pushed). To see what moves the box before forearm contact, I will step through target 0's first 12 s at 0.25 s resolution. I will look at the box displacement, base-to-box clearance, robot position and heading in the box frame, the forearm point relative to the box (ee_to_box), arm joints and the commands. If the box starts moving while the base clearance is about 0 (body or leg bump), the distorted approach drives the body into the box. If the clearance is large but the forearm or wrist is close, the arm sweeps the box outside the near_box window.

```python
k=0; p=P[k]; c=C[k]; o=arr(p,'obs',46); raw=arr(p,'raw',8); tt=p['t'].values-p['t'].values[0]
bp=np.c_[p['box_pos[0]'],p['box_pos[1]'],p['box_yaw']]; rp=np.c_[p['robot_pos[0]'],p['robot_pos[1]'],p['robot_yaw']]
idx=np.arange(0, np.searchsorted(tt,12.5), 12)
rows=[]
for i in idx:
    d=rp[i,:2]-bp[i,:2]; cb,sb=np.cos(bp[i,2]),np.sin(bp[i,2])
    rows.append(dict(t=tt[i].round(2), disp=np.hypot(p['box_disp_xy[0]'][i],p['box_disp_xy[1]'][i]).round(3), clear=round(rdist(corners(*bp[i],0.355,0.6),corners(*rp[i],0.84,0.36)),3),
        rx=(cb*d[0]+sb*d[1]).round(2), ry=(-sb*d[0]+cb*d[1]).round(2), ryaw=np.rad2deg(np.angle(np.exp(1j*(rp[i,2]-bp[i,2])))).round(0),
        e2b=o[i,19:22].round(2).tolist(), armq=o[i,9:14].round(2).tolist(), cmd=np.clip(raw[i,:3],-1,1).round(1).tolist(), arm=np.clip(raw[i,3:8],-1,1).round(1).tolist(), near=int(tg['phases'][k,i,0])))
print(pd.DataFrame(rows).to_string())
```