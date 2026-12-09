HYPOTHESIS: The extra laps come mainly from goal-yaw overshoots: a fast box rotation at about 49°/s through the goal yaw, after which the policy must walk around to the opposite face. These overshoots happen in contact modes where the clipped, delayed base executes inflated forward or turning components relative to the strafe, so the hand or forearm rotates the box too far.

The goal-entry analysis shows target entries are not faster than training ones (box speed about 0.09 vs 0.13-0.17 m/s). But the box re-enters the goal region dozens of times in some runs (47, 31, 19 entries) while hovering at corner_max ≈ 0.08-0.10 m. The terminal log of rollout 5 shows the residual is a yaw error of about −11° that the robot tries to fix by walking around the box. So the costly event is the yaw overshoot itself. To link it to the clip, I'll take the 64 goal-yaw crossings from run 35. For the second before each crossing I'll record the policy's mode (sweep-left with arm swung left and extended, forearm circling, or other) and the share of steps in which the executed command was distorted. I'll also record the executed and intended relative vx and wz, i.e. what Fix A would have executed instead. If most crossings follow distorted commands with inflated vx or wz, Fix A is directly aimed at the overshoot. If the commands were undistorted, overshoot comes from latency or box physics, and Fix A's benefit there would be limited.

```python
cross=[]
for k in range(16):
    p=P[k]; ye=np.degrees(p.yaw_err.to_numpy()); n=len(p)
    a=np.clip(G['actions'][k,:n],-1,1); it=0.3*a[:,:3]; ex=np.clip(it,-0.15,0.15)
    ang,ok=twist_angle(ex,it); ang=np.where(ok,ang,0)
    near=G['phases'][k,:n,0]
    s=np.where(ye>3,1,np.where(ye<-3,-1,0)); last=0; li=-1
    for i in range(n):
        if s[i]!=0:
            if last!=0 and s[i]!=last and i-li<150:
                zc=li+np.argmin(np.abs(ye[li:i+1])); w=slice(max(0,zc-50),zc)
                sweep=np.mean((a[w,3]>0.8)&(a[w,5]<-0.8)); circ=np.mean((np.abs(a[w,1])>0.9)&(np.abs(a[w,2])>0.5)&(np.sign(a[w,1])!=np.sign(a[w,2])))
                spd_ex=np.linalg.norm(ex[w],axis=1).mean(); spd_it=np.linalg.norm(it[w],axis=1).mean()
                cross.append(dict(k=k,sweep=sweep,circ=circ,near=near[w].mean(),dist_frac=np.mean(ang[w]>10),
                                  relvx_ex=np.mean(np.abs(ex[w,0]))/spd_ex,relvx_int=np.mean(np.abs(it[w,0]))/spd_it,
                                  relwz_ex=np.mean(np.abs(ex[w,2]))/spd_ex,relwz_int=np.mean(np.abs(it[w,2]))/spd_it))
            last=s[i]; li=i
cr=pd.DataFrame(cross); print('n',len(cr)); print(cr.drop(columns='k').describe().loc[['mean','50%']].round(3).to_string())
print('frac crossings with sweep mode >30% of preceding 1s:', np.mean(cr.sweep>0.3).round(3), ' circling>30%:', np.mean(cr.circ>0.3).round(3), ' distorted>50%:', np.mean(cr.dist_frac>0.5).round(3))
```