HYPOTHESIS: The target gripper's command ramp is ~3x slower. The policy's descend→lift switch is decided in the first few steps of closing, where gripper_qvel tells it to keep descending, and is then locked in by its own joint-velocity momentum. With 3x slower finger velocity the "keep descending" signal is too weak and the lift starts before contact; for the same reason the squeeze force after contact may build too slowly.

The swap test at the target switch (seed 0, t=79-80) shows the carry is carried almost entirely by joint_vel and joint_acc: swapping both back to t=76 turns dy +64 into a descend (dz -34). Carton-relative, pose and gripper inputs change nothing at that point. So the policy is a momentum-driven sequencer, and the only place to stop the premature lift is the decision just after the close command, where gripper qvel has strong influence (sweep in run 12). Before committing to fix A, I want to understand the other failure type: seeds 4 and 17 grasp, lift and carry but never place. I'll check whether the carton slips out of a weak grip (relative position drifts while a7 stays +1) or whether the policy opens or dithers the gripper. That tells me whether the fix must also cover the release/place phase.

```python
for e in [4,16]:
    print('seed',tg_seed[e])
    rows=[]
    for t in range(105,260,5):
        o=O_tg[e,t]
        rel=o[7:10]-o[49:52]
        rows.append((t,round(W_tg[e,t],4),round(o[62]-o[63],3),round(A_tg[e,t,7],2),tuple(tg['phases'][e,t].astype(int)),o[7:10].round(3),rel.round(3),o[49:52].round(3)))
    print(pd.DataFrame(rows,columns=['t','w','wv','a7','phases','milk','milk-eef','eef']).to_string(index=False))
    e_tr=idx[e]; print(' train first steps', tr['phase_first_step'][e_tr])
```