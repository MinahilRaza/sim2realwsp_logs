HYPOTHESIS: The target carton is shorter (its centre settles about 1.9 cm lower, 0.862 vs 0.881 m, which implies roughly 12.4 vs 16.2 cm tall), so the policy's learned approach height and grasp timing, tuned to the tall carton, often close the fingers above or onto the carton top and fail to get a two-pad grasp.

The carton centre in the target starts 2.55 cm lower and rests at z ≈ 0.862 m, versus 0.881 m in training, while x, y and rotation match. When grasps succeed, the grip site sits about 3 cm above the carton centre in the target versus about 5 cm in training, which is about 3 cm below the carton top in both cases. Next I'll compare full trajectories of matched failing seeds (1, 4, 35, 25, 37, 15): eef position, carton position, gripper command and finger opening every 10 steps. That will show where they diverge: closing too high, knocking the carton over, or hovering. I'll also compare finger opening at grasp in both environments to see whether the carton is also narrower (uniform scaling) or only shorter.

```python
def traj(ob, ac, ph, steps):
    rows=[]
    for t in steps:
        e=ob[t,O['eef_pos']]; m=ob[t,O['milk_pos']]; gq=ob[t,O['gripper_qpos']]
        rows.append([t]+list(np.round(e,3))+list(np.round(m,3))+[round(float(ac[t,7]),2), round(float(gq[0]-gq[1]),4)]+[int(x) for x in ph[t]])
    return pd.DataFrame(rows, columns=['t','ex','ey','ez','mx','my','mz','grip','fw','re','gr','li','ca','pl','bo'])
steps = list(range(0,200,10))
for s in [1,4]:
    i = list(seeds).index(s)
    print('seed',s,'TRAIN'); print(traj(otr[s],atr[s],tr['phases'][s],steps).to_string(index=False))
    print('seed',s,'TARGET'); print(traj(otg[i],atg[i],tg['phases'][i],steps).to_string(index=False))
```