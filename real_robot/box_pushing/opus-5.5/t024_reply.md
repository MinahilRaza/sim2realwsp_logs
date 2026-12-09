HYPOTHESIS: The target's per-component ±0.15 velocity cap distorts the policy's commanded motion. In 78% of target steps the executed-to-intended ratios differ by more than 1.5× between components, so orbit radii and approach/push directions are warped. Together with about 0.3 s of extra lag this makes the robot circle, overshoot and repeat manoeuvres, so it rarely finishes within 60 s.

The last run shows that the policy's command vectors mix saturated and unsaturated components, so a per-component cap halves only some of them. In the target, the orbit radius is changed by more than 10% in 52% of orbiting steps, and the vx/vy ratio is inflated by a median of 1.67×. A uniform halving of the three velocity outputs avoids this: executed command = 0.15·clip(a) = exactly half the training command, the same paths at half speed. Before designing it, I want to check the one remaining stage in the velocity path that I have not compared. The wrapper's vel_target differs from cmd_vel by up to 0.4, and the arm-control network (the same in both environments) apparently shapes the walking command. I will compare walk_cmd_vel vs vel_command in training with vel_target/sdk_sent_vel vs cmd_vel in the target. I will also check whether the arm-control stage modifies the velocity with a gain or offset. If both environments show the same relation, the cap and the walking-controller lag remain the only base-path differences, and the uniform output rescaling is the right first candidate.

```python
# training: walk_cmd_vel vs vel_command (lag 2-3)
vc=flat(tr,'vel_command',100); wc=flat(tr,'walk_cmd_vel',100)
L=3
for i,nm in enumerate(['vx','vy','wz']):
    # per-rollout lagged pairs
    xs=[];ys=[]
    for k in range(100):
        n=int(tr['length'][k]); a=tr['vel_command'][k,:n,i]; b=tr['walk_cmd_vel'][k,:n,i]; xs.append(a[:-L]); ys.append(b[L:])
    x=np.concatenate(xs); y=np.concatenate(ys)
    print('train',nm,'walk = %.3f*cmd + %.3f'%tuple(np.polyfit(x,y,1)), ' resid std %.3f'%np.std(y-np.polyval(np.polyfit(x,y,1),x)), ' |walk|max %.3f'%np.abs(y).max())
for i,nm in enumerate(['vx','vy','wz']):
    xs=[];ys=[];zs=[]
    for c in C:
        a=c[f'cmd_vel[{i}]'].values; b=c[f'wrapper_out.vel_smoothed[{i}]'].values; s=c[f'sdk_sent_vel[{i}]'].values
        xs.append(a[:-5]); ys.append(b[5:]); zs.append(s[8:]); 
    x=np.concatenate(xs); y=np.concatenate(ys)
    ok=~np.isnan(y)
    print('target',nm,'vel_smoothed = %.3f*cmd + %.3f'%tuple(np.polyfit(x[ok],y[ok],1)), ' resid std %.3f'%np.std(y[ok]-np.polyval(np.polyfit(x[ok],y[ok],1),x[ok])), '|vs| max %.3f'%np.nanmax(np.abs(y)))
c=C[5]; print(c[['cmd_vel[1]','wrapper_out.vel_target[1]','wrapper_out.vel_smoothed[1]','sdk_sent_vel[1]','lin_vel_b[1]']].iloc[2000:2040:2].round(3).to_string())
```