HYPOTHESIS: The target gripper's fingers are weak (force-limited, about 0.05 m/s). The policy gauges the gripper's opening from finger 2 alone, so a blocked door-side finger 1 is read as "open" and the hand pushes in and pins it. Reducing the push frees the finger, and target episode 7 shows this directly.

The escapes give the evidence I needed. In episode 7, finger 1 was pinned at 0.000 for 50 steps while the commanded push stayed at +32 to +40 mm (local y) with -13 to -17 mm in local z. The moment the push dropped (step 86: y -8 mm, z +15 mm), finger 1 began opening at its full 0.05 m/s and kept opening, even though the push later returned to between +12 and +31 mm. Reading finger 1 instead of finger 2 moves the push the same way (y +37 → +12 mm, z -13 → +3 mm on average), so the substitution should produce this escape on purpose. What remains is the side effect in the later phases: the substitution makes the policy pull harder and grip more there. I'll test whether that is actually a correction. The original policy pulls less in the target hold phase (33.7 versus 39.2 mm). Setting the target's finger readings to training-typical values in recorded target hold and pull states will show whether that deficit is caused by the misread finger state. If it is, the policy misreads the weak gripper in those phases too, and the global substitution is justified throughout.

```python
def effort(S, Wd=Wor, J=J_pull, u=u_pull):
    a=act(S,Wd); return ((0.05*a[:,:7])@J@u).mean()*1000, a[:,7].mean()
for k,n in [(2,'pull'),(3,'hold')]:
    St = Ot.reshape(-1,64)[ph_tg.reshape(-1)==k]; Sr = O.reshape(-1,64)[ph_tr.reshape(-1)==k]
    q1m, q2m = Sr[:,60].mean(), Sr[:,61].mean()
    S1=St.copy(); S1[:,60]=q1m; S1[:,61]=q2m
    S2=St.copy(); S2[:,61]=q2m
    S3=St.copy(); S3[:,60]=q1m
    print(f'{n}: train orig effort {effort(Sr)[0]:.1f} | target orig {effort(St)[0]:.1f}  target w/ train-typical both fingers {effort(S1)[0]:.1f}  only q2 {effort(S2)[0]:.1f}  only q1 {effort(S3)[0]:.1f}')
    print(f'      a7: train {effort(Sr)[1]:+.2f} target {effort(St)[1]:+.2f} -> both {effort(S1)[1]:+.2f} q2only {effort(S2)[1]:+.2f}')
# ep1 specifically (the pull failure)
S=Ot[1,200:500]
print('ep1 hold/pull effort orig', round(effort(S)[0],1), ' alpha0.5', round(effort(obs_alpha(S,0.5))[0],1), ' alpha1', round(effort(obs_alpha(S,1.0))[0],1), ' train ep1', round(effort(O[1,200:500])[0],1))
```