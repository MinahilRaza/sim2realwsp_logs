HYPOTHESIS: The target cube is about 3x heavier. Besides weakening the held lift, it changes contact outcomes during the grasp: in target ep6 the gripper closed about 2 cm higher on the cube, and the policy then pushes down and stalls. Fix A's small payload feed-forward does not address this.

The ep6 timeline is identical in both environments until about t = 85. In training the gripper descends to ez = .811 (about 1 cm below the cube centre), closes, and lifts at +22 mm/step. In the target the gripper starts closing earlier (a7 = +0.64 at t = 90 against -0.01 in training). It grips at ez ≈ .835, about 1.1 cm above the cube centre. The cube rises to .831 and falls back, and from then on the policy commands -15 to -24 mm/step downward, so the cube is pressed onto the table for the rest of the episode. Fix A changes this by only about +1.6 mm/step, which is negligible, so it will not rescue this failure mode. I will now look step by step at t = 82 to 125 in both environments to find which observation first diverges (cube position or rotation, finger width, joint velocity). I will also look at what drives the downward command after the high grasp. If the cube's own pose or velocity diverges first (a heavier cube reacting differently to finger contact), that confirms a mass-driven contact difference rather than noise.

```python
def steps(O, A, i, t0, t1, W=Wor):
    X=O[i]; a=policy_act(W,X)
    print(" t   cube xyz              quat xyzw                   ez     w       a7    uz    g2c_z  |qd|")
    for t in range(t0,t1):
        print(f"{t:3d} {X[t,0]:.4f} {X[t,1]:.4f} {X[t,2]:.4f} | {X[t,3]:+.3f} {X[t,4]:+.3f} {X[t,5]:+.3f} {X[t,6]:+.3f} | {X[t,47]:.4f} {X[t,56]-X[t,57]:.4f} {a[t,7]:+.2f} {uz(a[t:t+1])[0]*1e3:+6.1f} {X[t,9]:+.4f} {np.linalg.norm(X[t,31:38]):.2f}")
print("TARGET ep6"); steps(Otg,Atg,6,82,124,)
print("TRAIN ep6"); steps(Otr,Atr,6,82,108)
```