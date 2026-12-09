HYPOTHESIS: Unchanged. The target controller's ±0.15 per-axis limit and 2-4 times more base latency distort the executed base twist, and Fix A (velocity output rows × 0.5 with last_action compensation) restores the policy's intended twist.

The base command is spread over many layer-2 units (the top unit carries only 5% of the vy signal), and 73% of the velocity-row contribution comes from units that mainly drive the arm. The velocity output rows of W3/b3 are therefore the only place where the base command can be rescaled without touching the arm, which confirms where Fix A sits. One assumption in Fix A has not been checked: the arm-control stage passes the push policy's velocity through with only a small offset of its own. If it added a large velocity component independent of cmd_vel, halving cmd_vel would make that offset relatively bigger and distort the executed twist in a new way. I'll compare the arm-control stage's velocity target with its cmd_vel input in the target, and walk_cmd_vel with vel_command in training. I'll report the offset's typical size, and whether it scales with the command or is independent of it. A small offset (about 0.02 m/s) relative to the command range would mean Fix A's executed twist is dominated by the rescaled command, as assumed.

```python
for k in [0,5,8,12]:
    c=C[k]; cv=cols(c,'cmd_vel',3); vt=cols(c,'wrapper_out.vel_target',3); vs=cols(c,'wrapper_out.vel_smoothed',3)
    d=vt-cv
    print(k,'vt-cv mean',np.round(d.mean(0),3),'mean|.|',np.round(np.abs(d).mean(0),3),'p99|.|',np.round(np.percentile(np.abs(d),99,0),3),
          ' slope of vt on cv',np.round([np.polyfit(cv[:,j],vt[:,j],1)[0] for j in range(3)],2), ' vs-cv mean|.|',np.round(np.abs(vs-cv).mean(0),3))
d=[];s=[]
for e_ in range(100):
    n=int(T['length'][e_]); cv=T['vel_command'][e_,:n]; wc=T['walk_cmd_vel'][e_,:n]; d.append(wc-cv); s.append(cv)
d=np.concatenate(d); s=np.concatenate(s)
print('train walk-cmd mean',np.round(d.mean(0),3),'mean|.|',np.round(np.abs(d).mean(0),3),'p99',np.round(np.percentile(np.abs(d),99,0),3),' slope',np.round([np.polyfit(s[:,j],s[:,j]+d[:,j],1)[0] for j in range(3)],2))
```