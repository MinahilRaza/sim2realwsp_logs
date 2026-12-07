HYPOTHESIS: Two sensor corruptions on the pot position (a +1 cm world-x bias and 2.9 mm white noise) degrade the policy. The bias shifts all arm actions systematically by 0.04-0.08 (≈5-15% of action sd), which in closed loop moves the grippers about 1 cm off their learned grasp point. The noise adds 0.02-0.06 rms jitter per step; together these cause missed or slipping grasps.

The counterfactual passes on the training observations show the bias produces consistent mean action shifts, for example a[10] (robot1 joint 2) +0.08 and a[2] -0.05. The noise has zero mean but comparable rms, including on the gripper commands a[7] and a[15] (rms 0.039 / 0.023). These shifts are modest per step, so the failures must come through closed-loop accumulation or a few sensitive decisions. Next I want the actual failure mechanism in the target rollouts. For a few failed target episodes and their matched training episodes I will print time series of the true gripper-handle distance (bias removed), the gripper command, the finger opening and the grasp/lift flags around the grasp period. This shows whether robot0 ends up laterally off the handle, closes too early or too late, or drops the pot through spurious gripper opening. A clear lateral offset at closure would implicate the bias; gripper-command chatter during holding would implicate the noise.

```python
B = np.array([0.0098,0,0])
def summary(D, e, robot=0, steps=range(0,200,10)):
    o=D['obs'][e]; a=D['actions'][e]; ph=D['phases'][e]
    gcol = 13 if robot==0 else 16; acol = 7 if robot==0 else 15; qcol = 65 if robot==0 else 115
    rows=[]
    for t in steps:
        gv = o[t,gcol:gcol+3] - (B if D is tg else 0)
        rows.append([t]+list(np.round(gv*100,1))+[round(float(np.linalg.norm(gv)*100),1), round(float(a[t,acol]),2), round(float(o[t,qcol]*100),2), int(ph[t,2+robot]), int(ph[t,4]), round(float((o[t,2]-0.87)*100),1)])
    return pd.DataFrame(rows, columns=['t','dx','dy','dz','|d|cm','grip','fing','grasp','lift','e_cm'])
for s in [37, 5]:
    i = list(seeds_tg).index(s)
    print('=== seed',s,'robot0 TARGET (true rel. vector, cm)'); print(summary(tg,i,0,range(10,130,6)).T.to_string())
    print('=== seed',s,'robot0 TRAIN'); print(summary(tr,s,0,range(10,130,6)).T.to_string())
```