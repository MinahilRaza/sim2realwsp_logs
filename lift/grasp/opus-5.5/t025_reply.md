HYPOTHESIS: The target cube is about 3× heavier. Lift/hold actions are calibrated for the light cube (insufficient payload compensation), and possibly the grip force is not maximal, because the policy's chattering gripper command is integrated by sign. The heavy cube then slips, rotates out or stalls in marginal grasps.

The policy partly regulates cube height already: gripper hold height rises 0.41 m per m of grasp offset in training and 0.36 in the target, about 1.2 mm lower overall. Hold-margin loss is therefore real but modest (2 of 17 target successes ended within 4 mm of 0.84 m). Grasp/lift failures dominate. The extra upward bias a closed-gripper gate would add in empty-handed states (~1.8 mm/step) is small next to the policy's typical commands there (|uz| ≈ 4-5 mm/step closed-empty, 12 mm/step in reach). A new angle is grip force. If robosuite's Panda gripper integrates sign(a7) in steps of 0.01 into a finger target (remembered, to be verified), then with position actuators (~kp 1000, ±20 N limit, also remembered) the squeeze force depends on how many recent steps had a7 < 0. I will reconstruct the integrated gripper command from the recorded a7 signs and check it against free finger motion. Then I will compare the implied grip state during holds and failures between environments. Agreement between the model and free finger positions, plus non-maximal grip in the target failures (ep 15/16/6), would make grip firmness a second cause to fix.

```python
def grip_cmd(a7):
    c=np.zeros(len(a7)+1); 
    for t in range(len(a7)):
        c[t+1]=np.clip(c[t]+0.01*np.sign(a7[t]),-1,1)
    return c  # c[t] = command state before action t ; after action t is c[t+1]
# validate: in free phases (cube far, no contact) finger q1 should approach 0.02-0.02c
errs=[]
for i in range(20):
    c=grip_cmd(Atr[i,:,7]); q1=Otr[i,:,56]; tgt=0.02-0.02*c[1:]   # target after action t, compare with q1 at t+1
    d=np.linalg.norm(Otr[i,:,7:10],axis=1)
    m=(d[1:]>0.06)
    errs.append(np.abs(q1[1:][m[:]] - tgt[:-1][m]).mean() if m.sum() else np.nan)
print('mean |q1 - target| in free phase per ep', np.round(errs,4))
i=6; c=grip_cmd(Atr[i,:,7]); print('ep6 train c[0:20]', c[:20].round(2)); print('q1 0:20', Otr[i,:20,56].round(4)); print('pred target', (0.02-0.02*c[1:21]).round(4))
```