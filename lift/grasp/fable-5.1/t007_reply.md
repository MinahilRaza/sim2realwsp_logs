HYPOTHESIS: the arm dynamics are unchanged (free-motion trajectories agree to ~1e-6); the difference appears only when the gripper contacts the cube, so the target changes cube/gripper contact physics (friction, contact softness or cube mass), which makes grasps less secure.

The free-motion phase matches to within float noise in all three episodes, and divergence (dcube, dgrip jump by 3–4 orders of magnitude) starts exactly when the fingers reach the cube (ep0 step ~100, ep6 step ~84, ep15 step ~88). So the environment change is in the cube–gripper interaction. I will now compare, for all episodes where both runs succeed, the steady finger opening while holding (target vs training) and the finger closing speed, cube rotation (quat) and cube z during the hold, to characterise the change (e.g. fingers consistently stop wider → stiffer contact or weaker grip; cube slowly slipping → lower friction/heavier cube).

```python
rows=[]
for i in range(20):
    for name,R in [('tr',tr),('tg',tg)]:
        O=R['obs'][i]
        held = R['is_success'][i].astype(bool)
        if held.sum()>50:
            ts = np.where(held)[0]
            t0 = ts[0]
            sep = O[:,56]-O[:,57]
            rows.append([i,name,t0, sep[t0+5].round(4), sep[min(t0+100,499)].round(4), sep[499].round(4), (O[499,2]-O[499,47]).round(4), held.sum()])
        else:
            rows.append([i,name,-1,np.nan,np.nan,np.nan,np.nan,held.sum()])
df=pd.DataFrame(rows,columns=['ep','env','t_lift','sep+5','sep+100','sep_end','cube_minus_eef_z_end','n_held'])
print(df.pivot(index='ep',columns='env').to_string())
```