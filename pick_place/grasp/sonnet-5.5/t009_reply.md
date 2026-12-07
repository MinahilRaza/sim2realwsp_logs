HYPOTHESIS: The target gripper's finger speed is capped at ~2.5x below training. The policy starts its lift (joint-1 action switching to -1) about 4 steps after a sustained close command, while the gap is still ~0.065 m, as it learned with a fast gripper. In the target the fingers have not reached the carton when the hand rises, so the carton slides out (its gripper-frame z offset grows 0.049→0.081 m).

Run 8 shows the lift trigger fires on the same step (70) in both environments: the joint-1 action flips from +1 to -1 at gap 0.066 (train) and 0.063 (target). In training the fingers close onto the carton (gap 0.049) by step 74, before the hand has moved far. In the target the gap is still 0.054 at step 74, and by step 82 the carton has slid 3 cm down relative to the hand. The policy lifts before the slow fingers have gripped. I now need to find what the network uses to trigger the lift: the finger gap (gripper_qpos), the finger velocity (gripper_qvel), or arm/carton state independent of the gripper. I'll run counterfactual forward passes at the lift onsets of all 100 training episodes and the target episodes, replacing the gripper qpos with a range of symmetric gap values and the qvel with a range of closing velocities. I'll watch the joint-1 action and a linear "commanded eef-z velocity" proxy fitted from training data near grasps. If the lift switches on only when the gap falls below a fairly sharp threshold, the gap is the trigger.

```python
W = current_weights()
# proxy for commanded vertical hand motion: linear model actions -> next-step eef z change, fitted on train steps near grasp (data model)
rows_X=[]; rows_y=[]
for k in range(100):
    g=tr['phase_first_step'][k,1]
    if g<0: continue
    for t in range(max(0,g-20), min(499,g+20)):
        rows_X.append(tr['actions'][k,t,:7]); rows_y.append(tr['obs'][k,t+2,51]-tr['obs'][k,t+1,51])
zm = LinearRegression().fit(np.array(rows_X), np.array(rows_y)); print('zproxy coef', zm.coef_.round(4), 'R2', round(zm.score(np.array(rows_X), np.array(rows_y)),3))
def zcmd(a): return a[...,:7]@zm.coef_
# lift onset in train: first step >= grasp-10 where joint1 action < -0.5 after being >0
def lift_onset(a, g):
    for t in range(max(1,g-15), min(499,g+30)):
        if a[t,1]< -0.5 and a[t-1,1]>0: return t
    return -1
ons=[]
for k in range(100):
    g=tr['phase_first_step'][k,1]
    if g>=0:
        t=lift_onset(tr['actions'][k],g)
        if t>0: ons.append((k,t,g))
print('n train onsets', len(ons), 'onset - grasp step median', np.median([t-g for k,t,g in ons]))
gaps=[0.080,0.072,0.066,0.060,0.055,0.050,0.046]
O = np.array([tr['obs'][k,t] for k,t,g in ons])
print('gap at onset in train: median', np.median(O[:,60]-O[:,61]).round(4), 'qvel0 median', np.median(O[:,62]).round(4))
for vel in [0.0, -0.02, -0.06]:
    res=[]
    for gp in gaps:
        Oc=O.copy(); Oc[:,60]=gp/2; Oc[:,61]=-gp/2; Oc[:,62]=vel; Oc[:,63]=-vel
        a=policy_act(W,Oc); res.append((round(float(np.mean(a[:,1])),2), round(float(np.mean(zcmd(a))*1000),2)))
    print('qvel', vel, ' gap->(mean a1, zproxy mm/step):', list(zip(gaps,res)))
```