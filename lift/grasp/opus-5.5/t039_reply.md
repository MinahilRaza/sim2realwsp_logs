HYPOTHESIS: The target cube is about 3× heavier. The policy's payload compensation is sized for the light cube (stalls/sag, addressed by Fix A), and heavy cubes rotate out of marginal grasps. A cube that lands rolled onto a side face is read through the out-of-distribution tilt components of its quaternion, which holds the policy in a closed, empty-gripper hover instead of reopening.

The causal test supports the orientation-reading part. In the deadlocked target ep 15, every one of the four symmetry-equivalent upright readings of the same physical cube flips the gripper command from +0.54 to −0.31…−0.80 (negative on 98-100% of steps), i.e. reopen. The same holds for training deadlocks 57 and 65 under 3 of 4 and 2-3 of 4 yaw choices; ep 89 is not rescued. Exact symmetry canonicalisation is nonlinear and cannot be written into a linear first layer. The closest weight-level version is to stop the policy reading the tilt components (quaternion x, y) at all, since the cube's 90° symmetry makes them task-irrelevant once the cube rests on a face. I will test that counterfactual: set normalised quat x, y to zero (their training mean) in the deadlock states, in the target ep-16 stuck state and in all normal states. The aim is to see whether it rescues the deadlocks and how much it changes the policy in normal phases (reach, grasp, hold).

```python
def zero_xy(O):
    Oc=O.copy(); Oc[...,3]=om[3]; Oc[...,4]=om[4]; return Oc
for env,i,s,e in cases[:4]+[('target',16,140,380)]:
    O=(Otr if env=='train' else Otg)[i,s:e]
    a=policy_act(Wor,O); ac=policy_act(Wor,zero_xy(O))
    print(f"{env} ep{i}: orig a7 {a[:,7].mean():+.2f} neg {np.mean(a[:,7]<0):.2f} uz {uz(a).mean()*1e3:+.1f} | xy zeroed a7 {ac[:,7].mean():+.2f} neg {np.mean(ac[:,7]<0):.2f} uz {uz(ac).mean()*1e3:+.1f}")
for nm,O in [('train',Otr),('target',Otg)]:
    X,P,ep,tt=phases(O); a0=policy_act(Wor,X); a1=policy_act(Wor,zero_xy(X)); da=np.abs(a1-a0)
    for k,m in P.items():
        print(f"  {nm} {k:26s} mean|da| arm {da[m,:7].mean():.3f} a7 {da[m,7].mean():.3f} | sign flips a7 {np.mean(np.sign(a1[m,7])!=np.sign(a0[m,7])):.3f}")
```