HYPOTHESIS: unknown

The actions reproduce from the given weights (max error 3e-8), so the policy is deterministic and the data is consistent. Target and training trajectories stay essentially identical for the first ~80–100 steps and then diverge, which suggests the environment difference only matters in a particular phase (probably grasping/lifting, when the gripper contacts the cube). I will now print the timeline (cube z, eef z, gripper-to-cube distance, finger positions, gripper action, reward) around the divergence for ep0 and ep6 in both environments to see what physically happens differently there.

```python
def timeline(R, i, steps):
    O = R['obs'][i]; A = R['actions'][i]; r = R['rewards'][i]
    rows = []
    for t in steps:
        rows.append([t, *O[t,0:3].round(3), *O[t,45:48].round(3), np.linalg.norm(O[t,7:10]).round(3), *O[t,56:58].round(4), A[t,7].round(2), r[t].round(3)])
    return pd.DataFrame(rows, columns=['t','cx','cy','cz','ex','ey','ez','d','g0','g1','a_grip','r'])
steps = list(range(60, 140, 4))
print('ep0 TRAIN'); print(timeline(tr,0,steps).to_string(index=False))
print('ep0 TARGET'); print(timeline(tg,0,steps).to_string(index=False))
```