HYPOTHESIS: the target cube–finger contact is stiff (fingers stop at the cube surface instead of sinking in as in training), so (i) brief dips of the gripper command below zero now open the fingers enough to release the cube, (ii) off-centre closes push the cube away instead of centring it, and (iii) the policy, seeing an asymmetric/offset grasp it never experienced, does not command the lift (ep6).

The ep6 target hold shows the policy itself commanding almost no upward motion (mean joint-2 action −0.18 vs −0.50 in training, later ≈ 0), so the hover is a policy decision driven by unusual grasp observations (fingers 0.015/−0.034, offset d = 0.015), not arm sag. Also the arm moves only ~1/6 of the commanded 0.05·a per step, so the controller is slow in both environments. Next I need the gripper control law and the release mechanics: I will print the step-by-step gripper command, finger positions and velocities around the ep0 target release (steps 120–145) and around the initial close, to see how a_grip maps to finger motion (integrator vs direct target) and how large a negative dip is needed to lose the cube in the target.

```python
def gstep(R,i,t0,t1):
    O=R['obs'][i]; A=R['actions'][i]
    rows=[]
    for t in range(t0,t1):
        rows.append([t, A[t,7].round(2), O[t,56].round(4), O[t,57].round(4), O[t,58].round(3), O[t,59].round(3), O[t,2].round(3), O[t,47].round(3), int(R['is_success'][i][t])])
    return pd.DataFrame(rows,columns=['t','a_grip','g0','g1','gv0','gv1','cube_z','eef_z','succ'])
print('ep0 TARGET release'); print(gstep(tg,0,122,146).to_string(index=False))
print('ep0 TRAIN same steps'); print(gstep(tr,0,122,134).to_string(index=False))
print('ep0 TARGET close'); print(gstep(tg,0,80,104).to_string(index=False))
```