HYPOTHESIS: the policy uses its free finger (finger 2 = its own gripper target read back through obs 61) as a phase memory; in the target the lagging spring-loaded lever shifts the hand slightly ahead of the lever tip and the gripper set-point toward closed, so this memory drifts into "pull" while the handle is only ~1 rad turned, the push collapses and the handle springs back.

The a[1]/a[0] gaps are mostly attributable to arm posture and hand offset (consequences of the different trajectory), while the a[3]/a[5] collapse is the finger-memory effect, so the gripper command is the most direct controllable cause. A negative shift of the a7 output changes the approach-phase closing, so I need to know (a) whether the arm's approach actions depend on finger state at all (if not, open fingers during the approach only matter for collisions), and (b) how the first steps' strongly positive a7 and the later approach steps respond to the shift. I will compute approach-phase arm actions with fingers counterfactually open, and p(a7+δ>0) by time window for several δ.

```python
Xa=o_tr[appr_tr][::3]; a0=policy_act(W,Xa); Xa2=Xa.copy(); Xa2[:,60]=0.035; Xa2[:,61]=-0.035; a1=policy_act(W,Xa2)
print("approach arm actions, actual fingers:", a0.mean(0)[:7].round(2)); print("approach arm actions, fingers open :", a1.mean(0)[:7].round(2), " mean|da| arm:", np.abs(a1-a0)[:,:7].mean().round(3))
# by time window p(a7+δ>0) for training (all episodes), and target turn
for lo,hi in [(0,12),(12,25),(25,40),(40,55),(55,150),(150,250),(250,500)]:
    row=[]
    for db in [0,-0.2,-0.3,-0.4,-0.5]:
        row.append(f"{(a_tr[:,lo:hi,7]+db>0).mean():.2f}")
    print(f"train steps [{lo},{hi}): p(a7+δ>0) for δ=0,-.2,-.3,-.4,-.5:", row, " | target:", [f"{(a_tg[:,lo:hi,7]+db>0).mean():.2f}" for db in [0,-0.2,-0.3,-0.4,-0.5]])
```