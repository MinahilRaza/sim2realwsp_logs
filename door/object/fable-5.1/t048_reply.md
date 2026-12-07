HYPOTHESIS: The target handle resists turning (no free wobble, lagging start), the policy's push depends on the state matching training — most strongly on the gripper being open (restoring gripper features alone raises the turn-phase push from 0.47 to 0.90, more than any other group) — and in the target the fingers close early (a7 flips positive when the handle lags), after which the eef slides off the lever tip (dx overshoot of 1.5 cm) and the push collapses.

The group-swap result shows the deficit is distributed but dominated by the gripper state (1.39 std more closed in the target), with h2e (eef too low/forward relative to the lever), eef_quat and joint velocities contributing the rest, which are themselves consequences of the weaker push. Before designing the edit I need two things: how the gripper qpos responds to a7 (is it an integrator of sign(a7) with limited speed, so that a bias on a7 translates into a sustained open gripper?), and what the policy actually does in the opening phase (does it pull with a grasp — needing the gripper closed — or push the lever?). I check the gripper model against the data and print door/eef world positions in the opening phase of training ep2. If gripper qpos tracks a slow integral of sign(a7), biasing a7 negative during the near-handle phase will reliably keep fingers open; if the door is opened by pushing without a grasp, the close command is not needed for success.

```python
# gripper model check: compare grip qpos with running integrate of sign(a7)
def grip_model(a7, speed, g0=0.5):
    cur=g0; out=[]
    for a in a7:
        cur=np.clip(cur+speed*np.sign(a),-1,1); out.append(cur)
    return np.array(out)
e=2
for speed in (0.05,0.1,0.2,0.5):
    g=grip_model(Atr[e,:,7],speed); pred=0.02*(1-g)  # -1 -> 0.04 open, +1 -> 0 closed
    # fit lag? just correlate
    print('speed',speed,'corr with grip qpos TR ep2: %.3f  mean|err| %.4f'%(np.corrcoef(pred[5:], Otr[e,5:,60])[0,1], np.abs(pred[5:]-Otr[e,5:,60]).mean()), ' TG: %.3f'%np.corrcoef(grip_model(Atg[e,:,7],speed)*-0.02+0.02, Otg[e,:,60])[0,1])
# direct look: gripper qvel vs a7 sign at same step and previous steps
A7=Atr[:20,:-1,7].reshape(-1); dq=(Otr[:20,1:,60]-Otr[:20,:-1,60]).reshape(-1)
print('mean dq when a7>0: %.4f, when a7<0: %.4f'%(dq[A7>0].mean(), dq[A7<0].mean()))
# opening phase geometry in training ep2
print('t door_pos eef_pos hinge handle dist grip a7')
for t in range(150,215,5):
    o=Otr[e,t]; print(t, o[0:3].round(3), o[49:52].round(3), round(float(o[6]),2), round(float(o[13]),2), round(float(np.linalg.norm(o[10:13])),3), round(float(o[60]),3), round(float(Atr[e,t,7]),2))
print('train: fraction of successful episodes where gripper qpos <0.02 at any time in t>150 while hinge<0.3:',
      np.mean([((Otr[k,150:,60]<0.02)&(Otr[k,150:,6]<0.3)).any() for k in range(100) if Str[k]]))
```