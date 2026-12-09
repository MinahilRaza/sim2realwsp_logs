HYPOTHESIS: Not the input shifts. The policy is almost insensitive to the level-body gravity vector and to the sh1 shift (mean |Δaction| ≤ 0.016 at full strength), so the gap acts through the physical response. Most likely the ±0.15 velocity clip and extra latency change how its saturated strafe/yaw commands play out, so the forearm does not stay against the box and the policy falls into a strafe-then-sweep cycle.

The counterfactual passes rule out the proprioceptive input shifts as a cause: projected gravity and sh1 changes move actions by about 0.01. Any effect of the level body or lower shoulder must come through geometry, not through what the policy reads. The target trace showed the policy alternating between a pure strafe (vy ≈ -6 raw, wz ≈ 0, el0 folded) and a sweep (vy ≈ +3, wz ≈ +6, el0 extended). Training rollouts instead average simultaneous vy < 0 and wz > 0. Next I'll trace a long training rollout with the same start and goal (training 9 / target 9, and training 5 / target 5) in the same format, to see what pushing looks like when it works: robot distance, forearm proximity, how vy and wz combine, and how the box moves. If training shows continuous contact while strafing and yawing at once, with the robot at about 1.0 m, then the target breakdown lies in the circling motion. That motion depends on the vy/wz ratio, which the clip distorts.

```python
def trace_tr(e, a, b, stride=100):
    n=int(T['length'][e]); bp=T['box_pose'][e,:n]; rp=T['robot_pose'][e,:n]; ph=T['phases'][e,:n]; raw=T['actions'][e,:n]; o=T['obs'][e,:n]
    ang=np.degrees(np.arctan2(rp[:,1]-bp[:,1],rp[:,0]-bp[:,0])-bp[:,2]); ang=(ang+180)%360-180
    ce=T['corner_error'][e,:n].max(1); g=T['goal'][e]
    for i in range(a,min(b,n),stride):
        j=slice(max(0,i-25),i+25); bmv=np.hypot(*(bp[min(i+25,n-1),:2]-bp[max(0,i-25),:2]))
        ye=np.degrees((g[2]-bp[i,2]+np.pi)%(2*np.pi)-np.pi)
        print(f"{i*0.02:6.1f}s cm={ce[i]:.3f} ye={ye:+6.1f} bear={ang[i]:+5.0f} rbd={np.hypot(*(rp[i,:2]-bp[i,:2])):.2f} near={ph[j,0].mean():.2f} ff={np.nanmean(T['forearm_force'][e,j]):5.1f} bmove1s={bmv:.3f} "
              f"raw_v={np.round(np.clip(raw[i,:3],-9,9),2)} arm={np.round(np.clip(raw[i,3:],-1,1),2)} ee={np.round(o[i,19:22],2)}")
trace_tr(9, 0, 2500, 100)
```