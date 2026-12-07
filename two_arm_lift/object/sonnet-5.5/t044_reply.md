HYPOTHESIS: The target pot body is 1.2x larger, so the handles are 2.8 cm higher and 1.4 cm farther out. Approaching from above at the trained timing, the grippers end up over the handle loop about 3-5 cm inward of the outer bar. They never close around it: they rest on or inside the loop instead of straddling the bar.

Run 43 compared the grip-site offset from the handle in the pot frame:
- Successful training grasps sit close to the outer bar (y ≈ 0 to -1 cm, z ≈ -0.2 to -0.9 cm).
- In target failures the grippers stay 4-5 cm inward (robot0 y -0.048, robot1 +0.042) and about 1.5 cm high for the whole episode.
- The fingers in target stay at about 5 cm opening instead of closing to 3 cm (the bar width).

Next I'll trace a few matched episodes step by step to see whether the arm is blocked or the policy chooses that pose. I'll log these against the training episode with the same seed:
- grip-site offset;
- gripper command;
- finger opening;
- joint velocities.

If the gripper is commanded closed but the fingers stay open, the fingers are landing on the handle. If the arm moves smoothly to the inward pose, the policy is aiming there.

```python
def trace(seed, robot, steps):
    e = list(tg['seed']).index(seed); i = idx_tr[seed]
    out=[]
    for nm,D,k,d in [('TR',tr,i,(d0r,d1r)),('TG',tg,e,(d0t,d1t))]:
        dd = d[robot][k]; o = D['obs'][k]; a = D['actions'][k]; ph = D['phases'][k]
        fo = o[:,65]-o[:,66] if robot==0 else o[:,115]-o[:,116]
        jv = o[:,40:47] if robot==0 else o[:,90:97]
        ga = a[:,7] if robot==0 else a[:,15]
        for t in steps:
            out.append(f"{nm} t{t:3d} off {dd[t].round(3)} grip_a {ga[t]:+.2f} fopen {fo[t]:.3f} |jv| {np.abs(jv[t]).sum():.2f} reach {int(ph[t,robot])} grasp {int(ph[t,2+robot])} lift {int(ph[t,4])} potz {o[t,2]:.3f}")
    return "\n".join(out)
print('seed0 robot0'); print(trace(0,0,[10,20,30,40,50,60,80,120,250,450]))
print('seed0 robot1'); print(trace(0,1,[10,20,30,40,50,60,80,120,250,450]))
```