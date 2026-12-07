HYPOTHESIS: the target gripper's finger actuator is weaker (lower holding force): with the convention confirmed by the slip kinematics (q→0 = closed, +a7 = close), finger 1 on the trailing side of the pull is pushed open to its 0.04 stop by the door load, which the training gripper could hold; free-motion finger speed is also ~20% lower in the target

Free-motion finger opening with identical commands is deterministic in each environment and slower in the target at peak (Δq 0.0024 vs 0.0030 per step), consistent with a lower actuator force limit acting against finger damping; arm tracking and door load are unchanged. Before deciding how the policy could compensate, I need to know whether the gripper's integrated command state is already saturated "closed" during the turn/pull (then commanding harder cannot help and the fix must change the pull strategy) or whether the dithering command leaves the fingers only partially driven (then a positive bias on the gripper output would increase holding force). I will reconstruct the sign-integrated command state (robosuite-style ctrl += speed·sign(a), speed estimated ≈0.1 from the first 20 steps) through the turn and pull phases in both environments.

```python
def ctrl_state(a7, speed=0.1):
    c=np.zeros(len(a7)); s=0.0
    for t in range(len(a7)):
        s=np.clip(s+speed*np.sign(a7[t]),-1,1); c[t]=s
    return c
# estimate speed: fit the first 25 steps of ep 3 (finger free): q ≈ 0.0208 - 0.02*c? check rough consistency for a few speeds
for sp in [0.05,0.1,0.2]:
    c=ctrl_state(tr['actions'][3][:,7],sp)
    print('speed',sp,'ctrl at t=3,6,9,12,15:',np.round(c[[3,6,9,12,15]],2),'q0:',np.round(tr['obs'][3][[3,6,9,12,15],60],4))
# ctrl state during turn and pull phases
for name,data,E in [('train',tr,100),('target',tg,20)]:
    vals_turn=[];vals_pull=[];frac_sat=[]
    for e in range(E):
        o=data['obs'][e];a=data['actions'][e];hq=o[:,13];hinge=o[:,6]
        c=ctrl_state(a[:,7],0.1)
        turn=(hq>0.3)&(hq<1.3); pull=(hq>=1.5)&(hinge<0.3)
        if turn.sum()>3: vals_turn.append(c[turn].mean())
        if pull.sum()>3: vals_pull.append(c[pull].mean()); frac_sat.append((c[pull]>0.9).mean())
    print(name,'mean ctrl state turn %.2f pull %.2f, frac of pull steps saturated closed %.2f'%(np.mean(vals_turn),np.mean(vals_pull),np.mean(frac_sat)))
    print('  per-episode pull ctrl:',np.round(vals_pull[:20],2))
```