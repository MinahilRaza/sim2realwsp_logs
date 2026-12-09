HYPOTHESIS: The ±0.15 velocity clip plus the 2-4 times longer base latency make the policy's near bang-bang base commands oscillate on the robot, so it loses the steady circling-push pattern it uses in training and wanders around the box. A secondary robot-side limit keeps sh1 lower (forearm about 6 cm lower), but the arm-control network's arm outputs themselves are the same in both environments.

The regression shows vel_target = 0.5 × arm-control raw[0:3]; body pose targets are always zero on the robot. The arm outputs (indices 6-11) have nearly identical means in both environments, so the lower sh1 comes from the robot-side arm reference conversion or limits, which the push policy cannot change. More telling: the arm-control velocity outputs average (0.15, -0.38, 0.45) in training, i.e. a steady sideways-right plus yaw-left motion (circling while pushing). In the target they average about (0.10, -0.02, 0.02), suggesting the policy's sideways and yaw commands alternate in sign there. Next I'll compute, per rollout and per environment, the mean, sign-switch rate and dominant oscillation period of the policy's raw vy and wz outputs. If the target shows far more sign switches with a period of a few times the measured latency, latency-driven oscillation is confirmed as the main mechanism, and the fix should reduce the velocity loop gain.

```python
def osc_stats(a, dt=0.02):
    out={}
    for j,nm in enumerate(['vx','vy','wz']):
        x=np.clip(a[:,j],-1,1)
        s=np.sign(x[np.abs(x)>0.2])
        out[nm+'_mean']=x.mean()
        out[nm+'_sw_per_s']=np.sum(s[1:]!=s[:-1])/(len(x)*dt)
    return out
rt=[]
for e in range(100):
    n=int(T['length'][e]); rt.append(osc_stats(T['actions'][e,:n]))
rt=pd.DataFrame(rt)
rg=pd.DataFrame([osc_stats(G['actions'][k,:len(P[k])]) for k in range(16)])
print('TRAIN (median over 100)\n',rt.median().round(3))
print('TRAIN 0-15\n',rt.head(16).round(3).to_string())
print('TARGET\n',rg.round(3).to_string())
```