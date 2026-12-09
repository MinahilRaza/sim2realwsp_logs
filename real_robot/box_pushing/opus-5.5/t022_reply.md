HYPOTHESIS: The policy is strongly autoregressive: it latches onto a manoeuvre through its unclipped last_action input and switches when the geometry reaches learned trigger points. Those triggers implicitly assume training dynamics, where the base moves at up to 0.3 m/s and responds within about 0.1 s. In the target the base runs at half speed and responds 0.3-0.4 s later, so manoeuvres run past their intended end (over-rotation, overshoot) and take about twice as long.

The sensitivity analysis shows the actions depend most on last_action (by far), then ee_to_box, arm_q_rel and goal_rel. The base velocity inputs have little effect (|Δa| ≈ 0.01-0.02 per half-std), so the halved velocity readings are not a strong pathway. Projected gravity is negligible. To understand how the target rollouts lose time at task level, I will print a coarse timeline (every 2 s) of a long failure, target 8 (420 s; 9 s in training): max corner error, goal distance, yaw error, the robot's position in the box frame, near_box and the mean clipped commands. If it shows repeated push → overshoot → reposition cycles, the issue is overshoot. If it shows long stretches of walking without the box moving, repositioning speed or wrong maneuver choice is the main sink.

```python
def timeline(k, every_s=2.0, tmax=120):
    p=P[k]; c=C[k]; o=arr(p,'obs',46); raw=arr(p,'raw',8); tt=p['t'].values-p['t'].values[0]
    bp=np.c_[p['box_pos[0]'],p['box_pos[1]'],p['box_yaw']]; rp=np.c_[p['robot_pos[0]'],p['robot_pos[1]'],p['robot_yaw']]
    d=rp[:,:2]-bp[:,:2]; cb,sb=np.cos(bp[:,2]),np.sin(bp[:,2])
    rx= cb*d[:,0]+sb*d[:,1]; ry=-sb*d[:,0]+cb*d[:,1]   # robot pos in box frame
    rel_yaw = np.rad2deg(np.angle(np.exp(1j*(rp[:,2]-bp[:,2]))))
    ph=tg['phases'][k,:len(p)]
    rows=[]
    edges=np.arange(0,min(tt[-1],tmax),every_s)
    for t0 in edges:
        m=(tt>=t0)&(tt<t0+every_s)
        if not m.any(): continue
        i=np.where(m)[0][0]
        rows.append(dict(t=t0, cmax=p['corner_max'].values[i].round(2), gd=p['goal_dist'].values[i].round(2), e=p['yaw_err_deg'].values[i].round(0),
                         rx=rx[i].round(2), ry=ry[i].round(2), relyaw=rel_yaw[i].round(0), near=ph[m,0].mean().round(2),
                         cmd=np.clip(raw[m,:3],-1,1).mean(0).round(1).tolist(), sh0=np.clip(raw[m,3],-1,1).mean().round(1), boxmv=np.hypot(*(bp[np.where(m)[0][-1],:2]-bp[i,:2])).round(2)))
    return pd.DataFrame(rows)
print(timeline(8, 2.0, 130).to_string())
```