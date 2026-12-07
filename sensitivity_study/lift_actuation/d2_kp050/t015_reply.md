HYPOTHESIS: Besides the 2-step action delay, the arm moves more slowly in the target for the same saturated commands (a lower effective action gain or controller stiffness), so the descent is slower; the policy issues its close command at the same gripper-to-cube height as in training, but with less residual descent during closing the fingers grip the cube near its top edge (cube centre about 2.1 cm below the grip site vs about 1.0 cm in training), and the cube is then held low or slips.

The matched timelines for episode 2 show what goes wrong in the grasp. In both environments the policy starts closing when the cube is about 2-2.5 cm below the grip site. In training, though, the arm keeps descending during the roughly 6 steps of finger closure and the grasp settles at -1.0 cm. In the target it settles at -2.15 cm, so the fingers hold only the top part of a 4 cm cube, and after lifting the eef reaches 0.861 m while the cube stops at 0.839 m, just under the threshold. The descent itself is visibly slower in the target (eef z falls about 1.6 mm/step vs 2.4 mm/step) even though a1 and a3 are saturated at +1 in both. So there may be an additional gain reduction, which would also explain the lag-2 coefficient being about half the training lag-0 coefficient. To test this I'll compare joint velocities during long runs of saturated commands (same sign, |a| ≥ 0.99 for at least 6 steps, ignoring the first steps of each run) in the two environments. A ratio well below 1 would confirm a gain or stiffness reduction; a ratio near 1 would mean a pure delay, with the slow descent coming from different commands on the other joints.

```python
def sat_speed(d, eps, j, minrun=6, skip=4):
    vals=[]
    for e in eps:
        a=d['actions'][e][:,j]; v=d['obs'][e][:,31+j]
        sat = np.abs(a)>=0.99; sg=np.sign(a)
        t=0
        while t<500:
            if sat[t]:
                t2=t
                while t2<500 and sat[t2] and sg[t2]==sg[t]: t2+=1
                if t2-t>=minrun:
                    # velocity measured with delay offset: in target response lags 2 steps; use v at times after start+skip
                    for k in range(t+skip, t2):
                        vals.append(v[k]*sg[t])
                t=t2
            else: t+=1
    vals=np.array(vals)
    return len(vals), (np.median(vals) if len(vals) else np.nan), (np.percentile(vals,90) if len(vals) else np.nan)
rows=[]
for j in range(7):
    n1,m1,p1=sat_speed(tr,range(100),j); n2,m2,p2=sat_speed(tg,range(20),j)
    rows.append([j,n1,m1,p1,n2,m2,p2, m2/m1 if m1 else np.nan, p2/p1])
print(pd.DataFrame(rows,columns=['j','n_tr','med_v_tr','p90_tr','n_tg','med_v_tg','p90_tg','ratio_med','ratio_p90']).round(4).to_string())
# theoretical steady speed for kp=50 critically damped: 0.025*sqrt(50)
print('theory v_ss for kp=50:', 0.025*np.sqrt(50))
```