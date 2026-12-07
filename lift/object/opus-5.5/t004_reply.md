HYPOTHESIS: The cube in the target environment is larger (initial cube z ≈ 3-4 mm higher, fingers stop wider when grasping), so the policy sees cube heights outside its training range and closes the gripper at the wrong time or grips poorly.

Matched episodes show the cube's spawn and resting heights are consistently ~3-4 mm higher in the target (ep 0: rest 0.8238 vs 0.8199; ep 4: 0.8248 vs 0.8217; ep 2: 0.8246 vs 0.8214). The fingers also stop wider when grasping (ep 4 qpos sum 0.063 vs 0.054). In failed ep 2, the policy closed the gripper at step 78, while the eef was still 3.3 cm above the cube centre, missed the cube, and never recovered. In robosuite the cube spawns at table + half-size + 0.01, so the spawn z gives the half-size; finger separation can tell a larger cube apart from a raised table. Next I will compute, for all 100 training and 20 target episodes, the implied half-size (z0 - 0.81), the resting height, and the finger separation after grasp. I will also look at the normalisation stats for cube_z. A consistent shift in half-size together with wider grasp separation would confirm a larger cube. The same separation with a higher z would instead point to a raised table or a z offset in the observations.

```python
def ep_geom(D):
    rows=[]
    for e in range(D['obs'].shape[0]):
        o=D['obs'][e]
        z0=o[0,2]; zrest=o[60,2]
        # finger separation at first time grasp settled: 10 steps after first gripper action>0.5 while d<0.02
        sep=o[:,56]-o[:,57]
        q=o[0,3:7]
        yaw=2*np.arctan2(q[2],q[3])
        rows.append(dict(ep=e,z0=z0,half=z0-0.81,zrest=zrest,eefz0=o[0,47],sep_min=sep[80:200].min(),sep150=sep[150],yaw=np.degrees(yaw)%90, succ=D['success'][e]))
    return pd.DataFrame(rows)
gt=ep_geom(tr); gg=ep_geom(tg)
print('train half range', gt.half.min(), gt.half.max())
print('target half range', gg.half.min(), gg.half.max())
cmp=pd.DataFrame({'ep':range(20),'half_tr':gt.half[:20],'half_tg':gg.half,'ratio':gg.half/gt.half[:20],'diff':gg.half-gt.half[:20],'rest_tr':gt.zrest[:20],'rest_tg':gg.zrest,
                 'sep150_tr':gt.sep150[:20],'sep150_tg':gg.sep150,'yaw':gt.yaw[:20],'yaw_tg':gg.yaw,'succ_tg':gg.succ})
print(cmp.round(4).to_string())
print('NORM keys', NORM.keys() if isinstance(NORM,dict) else type(NORM))
```