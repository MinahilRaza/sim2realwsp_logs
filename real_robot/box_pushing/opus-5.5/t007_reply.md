HYPOTHESIS: The target controller clips each base velocity component at ±0.15 instead of the trained ±0.3. The policy saturates vy and yaw-rate in about 85% of steps (training mean |cmd| = 0.15, 0.26, 0.26), so the robot moves and turns at about half the intended speed. Because the clip acts per component, it also distorts the direction of the velocity command. This probably slows every phase and may cause poor settling at the goal.

The last run shows the realised base speeds in the target (≈0.09, 0.13, 0.135) are about half of training (0.148, 0.257, 0.260). cmd_vel never exceeds 0.15, while the policy's act_vel exceeds 0.15 in 70-90% of steps for vy and wz. The rest of the velocity path tracks the command in both environments, but vel_target and sdk_sent differ from cmd_vel by up to 0.4. I still need to understand that difference: it could be smoothing or the arm-control network modifying the command. Before choosing a fix I need to know where time is lost. Many target rollouts reach at_goal early but only reach SUCCESS much later (e.g. 4127 → 14101 steps), so I will count entries into and exits from at_goal and compare them with training. I will also measure the box speed and corner error around the at_goal episodes. If the target shows many short at_goal visits that break off before 1 s while training settles quickly, the main time loss is near-goal settling and not only slow approach.

```python
def runs(b):
    b = b.astype(int); d = np.diff(np.r_[0,b,0]); s = np.where(d==1)[0]; e = np.where(d==-1)[0]; return list(zip(s,e-s))
def summarize(D, E, dt=0.02):
    out=[]
    for k in range(E):
        n = int(D['length'][k]); ph = D['phases'][k,:n]
        r = runs(ph[:,2])
        out.append(dict(k=k, n=n, near=D['phase_first_step'][k,0], mov=D['phase_first_step'][k,1], atg=D['phase_first_step'][k,2], succ=D['phase_first_step'][k,3],
                        n_atgoal_visits=len(r), visit_len_steps=[l for s,l in r][:12], frac_atgoal=ph[:,2].mean().round(3)))
    return pd.DataFrame(out)
print('TARGET'); print(summarize(tg,16).to_string())
print('TRAIN 0-15'); print(summarize(tr,16).to_string())
```