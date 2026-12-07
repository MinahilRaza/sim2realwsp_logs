HYPOTHESIS: The target gripper's command ramp is ~3x slower. The policy's grasp and release timing assumes the fast training gripper: it lifts before the fingers close, and in seeds 4 and 17 it commands release while carrying, but the fingers only open ~15-20 steps later. By then the hand has carried the carton past the compartment (x < -0.095) and it falls outside.

The two "grasped but failed" episodes are release failures, not slips. The grip held through the carry and the policy switched a7 to -1 over the compartment at x≈-0.03 to -0.05 m. Because the ramp integrator was saturated at "fully closed" while the fingers were blocked at 0.04 m, nothing happened for ~15-20 steps (qvel = 0). The fingers opened at x≈-0.15 to -0.18 m and the carton fell to the floor (z≈0.02). So the slow gripper hurts at both ends, and the release dead time is invisible to the network: qvel is 0 throughout. Next I'll quantify release timing in both environments over all episodes. For each, I'll record the release command onset, the steps until the fingers actually open, the hand speed and carton position at command and at opening, and whether the carton lands in the compartment. This gives the extra delay the fix must absorb and shows how the 10 target successes release in time.

```python
def release_events(O,A,P,E):
    rows=[]
    for e in range(E):
        a=A[e,:,7]; g=P[e,:,1]; w=O[e,:,60]-O[e,:,61]
        # find first t where gripper held >=8 of previous 10 steps with a7>0 and now a7<0 sustained 3 steps, and carton lifted
        for t in range(20,497):
            if (a[t:t+3]<0).all() and (a[t-10:t]>0).sum()>=8 and O[e,t,9]>0.90:
                # opening start
                op=None
                for u in range(t,min(t+60,499)):
                    if w[u]-w[t]>0.003: op=u;break
                vh=np.linalg.norm(O[e,t,49:52]-O[e,t-1,49:52])*1000
                land=P[e,min(op+15,499) if op else 499,4] if op else False
                rows.append((e,t,op,(op-t) if op else None, round(vh,1), O[e,t,7:10].round(3), O[e,op,7:10].round(3) if op else None, bool(land)))
                break
    return pd.DataFrame(rows,columns=['e','rel_cmd','open_step','delay','hand_mm_per_step','milk_at_cmd','milk_at_open','placed_15_after'])
rtr=release_events(O_tr,A_tr,tr['phases'],100); rtg=release_events(O_tg,A_tg,tg['phases'],20)
print('train n',len(rtr)); print(rtr['delay'].describe().round(1)); print('train hand speed at cmd', rtr.hand_mm_per_step.describe().round(1))
print('train placed frac', rtr.placed_15_after.mean())
rtg['seed']=tg_seed[rtg.e.values]; print(rtg.to_string())
```