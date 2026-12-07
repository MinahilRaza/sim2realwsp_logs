HYPOTHESIS: The only environment difference is the corrupted pot-position sensor (+1 cm world-x bias plus σ≈2.9 mm white noise on all pot-derived inputs). The arm, controller and gripper dynamics are unchanged, so the failures come from the closed-loop drift this corruption causes.

The dynamics regressions match between the environments for all 14 joints: action gain about 0.087, velocity carry-over about 0.44, residual sd identical. The finger response to the gripper command is also identical (-0.00181 per unit command). So the arms respond to commands exactly as in training, and the different states in seed 37 must have built up from slightly different commands. Four of the ten target failures (seeds 11, 30, 33, 36) fail in training as well, so the target-specific failures are seeds 5, 7, 12, 28, 37 and 43. Next I will look at the second failure type (seed 12: both arms grasp and lift, but no success) and at seed 7, printing both arms, pot height and tilt over time. This tells me whether noise or bias also breaks the lift/hold phase (for example through grasp chatter or tilt), or only the approach and grasp.

```python
def pot_tilt(q):
    cz = 1-2*(q[...,0]**2+q[...,1]**2); return np.degrees(np.arccos(np.clip(cz,-1,1)))
def summ2(D, e, steps, bias):
    o=D['obs'][e]; a=D['actions'][e]; ph=D['phases'][e]
    rows=[]
    for t in steps:
        g0=o[t,13:16]-bias; g1=o[t,16:19]-bias
        rows.append([t, round(np.linalg.norm(g0)*100,1), round(float(a[t,7]),2), round(float(o[t,65]*100),1), int(ph[t,2]),
                     round(np.linalg.norm(g1)*100,1), round(float(a[t,15]),2), round(float(o[t,115]*100),1), int(ph[t,3]),
                     round(float((o[t,2]-bias[2]-0.87)*100),1), round(float(pot_tilt(o[t,3:7])),1), round(float(D['rewards'][e,t]),2)])
    return pd.DataFrame(rows, columns=['t','d0','g0cmd','f0','gr0','d1','g1cmd','f1','gr1','e_cm','tilt','r']).T
for s in [12]:
    i=list(seeds_tg).index(s)
    print('seed',s,'TARGET'); print(summ2(tg,i,range(30,500,25),B).to_string())
    print('seed',s,'TRAIN'); print(summ2(tr,s,range(30,500,25),np.zeros(3)).to_string())
```