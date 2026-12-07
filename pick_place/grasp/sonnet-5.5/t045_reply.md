HYPOTHESIS: The target gripper closes about 2.5x more slowly: a linear ramp of about 0.0024 m/step, versus about 0.006 m/step that settles within 6–7 steps in training. The policy's timed grasp makes the arm move on before the fingers have closed, so it tips the carton or grips it badly.

The step responses settle the gripper question. Across all 10 matched episodes, the target gripper closes at a constant ~0.0023–0.0025 m/step and needs about 14 steps to go from 0.079 to 0.048. In training the same command closes the fingers in about 6 steps. The arm dynamics are nearly unchanged (run 43), so the gripper's closing speed is the environment difference. Before deciding on a fix I need to know how the policy times the arm after it commands "close". Does it wait for the gap to shrink, i.e. read gripper_qpos/qvel, or does it move on a fixed schedule? I will measure, in matched episodes, how far the grip site moves (and in which direction) in the 20 steps after the first close command, along with the gap. If the arm moves on while the target gap is still above 0.05, the problem is the arm not waiting. I am also recording the findings in notes.md now.

```python
notes = """# NOTES (restart after run 40)
## Findings
- Target failures: 8/10 never grasp (carton tipped to tilt 90deg, z=0.838, during grasp attempt ~t80-150); seeds 4,17 grasp+carry but carton ends on floor (z=0.02).
- Arm joint dynamics ~same in both envs (run 43: dq_t+1=A dq_t + B*0.05a, B within ~10%).
- GRIPPER IS SLOWER in target (run 44): under sustained close (a7=+1) gap closes linearly ~0.0024 m/step (0.079->0.048 in ~14 steps);
  train closes ~0.005-0.006 m/step, settles in ~6-7 steps. Opening rate TBD.
- Contact gap at grasp onset similar in both envs (run 40): train 0.031-0.063, target 0.042-0.052.
"""
os.makedirs('/work',exist_ok=True); open('/work/notes.md','w').write(notes)
def after_close(s):
    i=int(np.where(tg['seed']==s)[0][0]); j=int(np.where(tr['seed']==s)[0][0])
    for nm,d,e in [('TR',tr,j),('TG',tg,i)]:
        t0=first_close(d,e); o=d['obs'][e]; g=o[:,60]-o[:,61]; eef=o[:,49:52]; mp=o[:,7:10]
        x,y,z,w=o[:,10:14].T; tilt=np.degrees(np.arccos(np.clip(1-2*(x*x+y*y),-1,1)))
        rows=[]
        for k in [0,3,6,9,12,15,20,25]:
            t=t0+k; de=(eef[t]-eef[t0])*100
            rows.append(f"+{k}:g{g[t]:.3f} dE({de[0]:+.1f},{de[1]:+.1f},{de[2]:+.1f})cm til{tilt[t]:.0f} gp{int(d['phases'][e,t,1])}")
        print(f"s{s:2d} {nm} t0={t0} ", ' '.join(rows))
for s in [0,3,10,4,17,7,15]: after_close(s)
```