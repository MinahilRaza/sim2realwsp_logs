HYPOTHESIS: The target cube is about 3x heavier. Under the policy's torque-like joint commands (impedance with gravity compensation that excludes the payload), held cubes sag and sometimes sink below the success height or slip. Separately, chaotic grasp-time divergences produce a few never-lifted episodes.

The drop list shows that the reward lost in target ep0 and ep8 comes from losing the cube after lift-off: ep0 drops at 151 and 262, ep8 at 120 and 298, and both are re-grasped later. Arm-command chatter before these drops (0.15 to 0.9) is no higher than typical held chatter (0.79 train, 0.82 target), so chatter is not the trigger. Two different drop types appear. In ep0 at 151 the cube slid 1.4 cm down in the grip. In ep8 at 120 the cube-gripper offset hardly changed while the gripper stayed closed (w 0.046), so the whole arm must have sunk with the cube. I will plot both episodes around each drop: cube height, gripper height, offset, vertical command and finger width. If ez itself falls during the hold, the arm is sagging under the payload, and Fix A's feed-forward targets exactly that. If the offset collapses at constant ez, it is grip slip, which a feed-forward cannot cure and which instead calls for gentler motion.

```python
for i,(t0,t1) in [(8,(104,200)),(0,(104,225))]:
    X=Otg[i]; a_or=policy_act(Wor,X); a_fx=policy_act(WA,X)
    print(f"TARGET ep{i}  t  cz     ez     off     w      a7   uz_rec  uz_fx  |qd|")
    for t in range(t0,t1,3):
        print(f"  {t:3d} {X[t,2]:.4f} {X[t,47]:.4f} {X[t,2]-X[t,47]:+.4f} {X[t,56]-X[t,57]:.4f} {Atg[i,t,7]:+.2f} {uz(Atg[i,t:t+1])[0]*1e3:+6.1f} {uz(a_fx[t:t+1])[0]*1e3:+6.1f} {np.linalg.norm(X[t,31:38]):.2f}")
```