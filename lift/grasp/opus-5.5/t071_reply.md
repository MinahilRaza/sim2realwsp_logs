HYPOTHESIS: The target cube is about 3x heavier, so the policy's torque-like commands supply payload support sized for the light training cube (0.91 against the 2.52 mm/step-equivalent now needed). Held cubes sag and slip lower, and marginal grasps stall pressing the cube on the table. A gripper-closed payload feed-forward of the measured extra weight restores the training force balance.

The comparison favours Fix A clearly. It leaves the approach phase and the gripper action untouched (|Δa| = 0.0000 in both environments). It adds +1.6 to +1.66 mm/step in every phase where the cube is in the gripper: held in both environments, the target stalls (+1.61), and closed-empty states (+1.60). In lift-off it adds +0.96, because many lift-off actions are already clipped at ±1. Gating by the holding units (Fix A2) gives the same hold support but only +0.71 in the stalls, where it matters most. Scaling the pitch-joint outputs (Fix B ×1.5) disturbs the approach (|Δa| ≈ 0.015), adds almost no hold support (+0.06 train, +0.79 target), and makes the stalls worse (-1.11). Doubling Fix A would overshoot the measured force balance, so I keep the physically estimated magnitude. Now I will confirm the files in /work/edited are exactly make_fixA(original, dff): only column 191 and the bias, only rows 1, 3, 5. I will print the exact dff values, check that a7 is unchanged on all recorded states, report the share of all recorded steps per environment whose arm action changes, and refresh the notebook and backup.

```python
Wcur=current_weights()
dW2=Wcur['W2']-load_original('W2'); db2=Wcur['b2']-load_original('b2')
print("exact dff:", repr(dff))
nz=np.argwhere(np.abs(dW2)>0); print("nonzero dW2 entries:", nz.tolist(), "values", np.round(dW2[np.abs(dW2)>0],6))
print("db2:", np.round(db2,6), " == dff/2:", np.allclose(db2,dff/2), np.allclose(dW2[:,191],dff/2))
print("other tensors identical:", all(np.array_equal(Wcur[k],load_original(k)) for k in ['W0','b0','W1','b1']))
for nm,O in [('train',Otr),('target',Otg)]:
    X_=O.reshape(-1,60); a0=policy_act(Wor,X_); a1=policy_act(Wcur,X_)
    ch=np.abs(a1[:,:7]-a0[:,:7]).max(1)
    print(f"{nm}: a7 max change {np.abs(a1[:,7]-a0[:,7]).max():.2e}; steps with arm change >0.005: {np.mean(ch>0.005):.2f}; >0.02: {np.mean(ch>0.02):.2f}; mean duz all {(uz(a1)-uz(a0)).mean()*1e3:+.2f} mm/step")
import shutil
shutil.copytree('/work/edited','/work/best_1',dirs_exist_ok=True)
with open('/work/notes.md','a') as f: f.write("""
## Fix comparison (run 70), duz mm/step [liftoff, stall(tg), held tr, held tg, closed-empty], approach |da|:
- FixA (h191 gate, dff): +0.96 +1.61 +1.66 +1.64 +1.60, approach 0.0000, a7 unchanged -> hold +2.8 mm. CHOSEN.
- FixA2 (h125/h64 gate): +0.92 +0.71 +1.66 +1.65 +1.21 (weak in stalls).
- FixA x2: double everything (+5.6 mm hold) - overshoots measured force balance; not chosen.
- FixB (rows 1,3,5 x1.5): approach |da| .015, held +0.06/+0.79, stall -1.11 (worse). Rejected.
- Rejected: wrist-yaw alignment (run 54), width-gated reopen (run 62), slip/cube-height unit (diffuse, needs new gated unit; slip-only failure risk ~0.2% after FixA).
CURRENT BEST = FixA (/work/edited == /work/best_1).
""")
```