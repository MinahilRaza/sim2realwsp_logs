HYPOTHESIS: The target gripper's ramp is about 3x slower in both directions. In the original policy the slowly closing fingers read as nearly stopped, so lift starts during closing. Even after recalibrating that, the extra closing time lets a joint-acceleration-driven lift trigger fire before contact.

Run 53 shows the residual premature lifts under Fix A (seeds 3, 7, 8, 9, 22) are triggered almost entirely by joint_acc, and in 7 and 9 also by joint_vel. Swapping in the previous step's arm accelerations turns dz from +1 to +10 back to -12 to -57. Seed 3 is also sensitive to gripper_qvel. So the lift has an arm-dynamics trigger. One possibility is that the policy reads "my downward push has been arrested" as "contact made", which in training coincides with the fingers closing. In the target the push lasts about 3x longer, so the hand may hit the carton top or stall before the fingers close.

I will test this by tracing eef z, eef vz and the joint_acc norm over the steps before each premature initiation. For comparison I will use training lift onsets after true contact. If target initiations follow a descent that was arrested (vz goes from negative to about 0 while the fingers are still wide), the trigger is "push blocked". That would argue for also scaling down the closing-phase push in proportion to the longer closing. If not, the joint_acc trigger is just arm noise and needs different handling.

```python
def acc_norm(o): 
    return np.linalg.norm(o[...,42:49],axis=-1)
for s,t in [(3,148),(7,76),(8,60),(9,70),(22,80),(0,78),(18,83),(21,60)]:
    e=int(np.where(seeds_tg==s)[0][0]); o=tg['obs'][e]; w=o[:,60]-o[:,61]
    ts=range(t-8,t+3)
    print(s, [(tt, round(float(o[tt,51]),3), round(float(vz_tg[e,tt]),1), round(float(w[tt]),3), round(float(acc_norm(o[tt])),1)) for tt in ts])
# training: lift onset after contact: grasp onset g, show t=g-6..g+4
print('TRAIN examples')
for s in [0,3,7,9,17,22]:
    o=tr['obs'][s]; w=o[:,60]-o[:,61]; g=tr['phase_first_step'][s][1]
    if g<0: continue
    print(s,'g',g,[(tt, round(float(o[tt,51]),3), round(float(vz_tr[s,tt]),1), round(float(w[tt]),3), round(float(acc_norm(o[tt])),1)) for tt in range(g-6,g+5)])
```