HYPOTHESIS: The target environment delays the whole action vector, arm and gripper, by ~2 control steps and responds more weakly: steady-state joint speed per unit action is ≈0.73× of training, matching a joint servo with kp≈25 instead of 50. The policy's closed-loop behaviour around the handle is therefore late and under-powered.

With a 2-step delay, the target joint dynamics coefficients (dq: 0.0012·a, 0.80·v·dt; dv: 0.043·a, −0.36·v) match the closed-form prediction for kp≈20–25 better than a simple action scaling at kp=50. The gripper also responds 2–3 steps late (finger-velocity correlation peaks at lag 2–3 instead of 0). Delay plus reduced gain explains the slower reaching (68 vs 47 steps). I still need to know why 9/20 episodes stall with the handle at ~1.1 rad and the gripper open. Next I'll print time series around the turn/pull phase for a failing target episode (2), its successful training twin, and a successful target episode (3): handle angle, hinge, gripper command, finger opening, handle distance, and arm actions. That locates the decision that goes wrong.

```python
def tl(D,e,ts):
    o=D['obs'][e]; a=D['actions'][e]
    rows=[]
    for t in ts:
        rows.append([t, o[t,13], o[t,6], np.linalg.norm(o[t,10:13]), o[t,60]-o[t,61], a[t,7]]+list(a[t,:7]))
    return pd.DataFrame(rows,columns=['t','hq','hinge','dist','grip_w','a_g']+[f'a{j}' for j in range(7)]).round(3)
ts=list(range(40,320,10))
print('TRAIN ep2'); print(tl(tr,2,list(range(40,200,8))).to_string(index=False))
print('TARGET ep2 (fail)'); print(tl(tg,2,ts).to_string(index=False))
```