HYPOTHESIS: Robot0's gripper is force-limited in the target environment (fingers about 1.8x slower). The policy uses robot0's finger velocity as a "gripper busy, hold the arm" signal, both when the fingers open at the start of the episode and while they close on the handle, so the slower target fingers under-signal "busy" and robot0 moves on too early.

A's action changes are concentrated where robot0's fingers move:
- steps 0-10 in training (fast opening), with mean max change 0.32-0.46 but only about 0.1 mm/step change in vertical motion;
- steps 5-15 in the target, where the fingers are still opening slowly;
- steps 30-60 in both, during closing.

Held-phase changes stay small (0.03-0.06). The steps 5-15 change in the target is new information: there the original policy treats robot0's slowly opening fingers as nearly done, and A makes it treat them as still busy. Before accepting A I need to know what "busy" means for the arm in the approach phase. Does it slow or redirect the reach toward the handle, which would be benign or even correct while the fingers are still opening? Or does it push the arm somewhere odd? I will translate the action change into predicted grip-site displacement (x, y, z) with the regression map, and list which robot0 joints change most, for target steps 5-15 and training steps 0-10.

```python
B0full=B0[:7,:]; 
def eef_pred(a): return (a[:,0:7]@B0full)*1000
for nm,d,eps,(t0,t1) in [('target 5-15',tg,range(20),(5,15)),('train 0-10',tr,range(100),(0,10)),('target 30-60',tg,range(20),(30,60))]:
    O=d['obs'][list(eps),t0:t1].reshape(-1,119)
    a0=policy_act(Worig,O); a1=policy_act(WA,O)
    print(nm, 'mean |da| per robot0 joint', np.abs(a1[:,:7]-a0[:,:7]).mean(0).round(3), ' a7 mean o/A', a0[:,7].mean().round(2), a1[:,7].mean().round(2))
    print('    pred eef step mm orig', eef_pred(a0).mean(0).round(2), ' A', eef_pred(a1).mean(0).round(2), ' mean |diff|', np.abs(eef_pred(a1)-eef_pred(a0)).mean(0).round(2))
    print('    finger v mean', O[:,67].mean().round(3), ' recorded rel0', O[:,13:16].mean(0).round(3))
```