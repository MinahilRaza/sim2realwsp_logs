HYPOTHESIS: the target gripper or finger actuation is slightly different (fingers close about 8% slower for the same command, and one finger ends up at its open limit during the pull). That changes the grasp on the handle, so the door opens later and sometimes slips back.

Handle and hinge settling in the first steps differs by only 1e-3 to 1e-2 relative, which is negligible. The gripper difference, by contrast, appears before any contact: ep 2 has identical a7 at steps 1–2, yet the fingers are 2e-4 less closed. The three fail-to-grasp episodes in the target look the same as the six training failures (stuck 3.5–4 cm from the handle), so those are not a target-specific effect. Next I'll align the matched episodes by the handle-turn event and test paired, per observation field, which differences are systematic. I'll also fit the finger response to a7 in the pre-contact phase for both environments.

```python
# Phase-aligned paired comparison for matched successful-in-both episodes
both=[i for i in range(20) if P_tr.t_turn[i]>0 and P_tg.t_turn[i]>0 and P_tr.t_open[i]>0 and P_tg.t_open[i]>0]
print("both", both)
offs=[-30,0,20,40,80,150]
names=['joint_pos','joint_vel','eef_pos','handle_to_eef_pos','gripper_qpos','gripper_qvel','handle_qpos','hinge_qpos']
rows=[]
for k in names:
    s=OBS_FIELDS[k]
    for o in offs:
        dif=[]
        for i in both:
            a=P_tr.t_turn[i]+o; b=P_tg.t_turn[i]+o
            if a<500 and b<500 and a>=0 and b>=0:
                dif.append(O_tg[i,b,s]-O_tr[i,a,s])
        dif=np.array(dif)  # [n, dim]
        m=dif.mean(0); se=dif.std(0)/np.sqrt(len(dif))
        z=m/(se+1e-12)
        j=np.argmax(np.abs(z))
        rows.append((k,o,j,m[j],z[j]))
print(pd.DataFrame(rows,columns=['field','offset','dim','mean_diff','z']).round(4).to_string())
```