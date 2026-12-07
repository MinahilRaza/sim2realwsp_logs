HYPOTHESIS: The target cube is about 3x heavier. The policy's lift-off command after closing is sized for the light training cube, so in marginal grasps (high or tilted) the cube never leaves the table. Without the rising cube the policy never enters its "lifting" regime and stalls closed on the cube for hundreds of steps. This, more than in-hold slip, is what produces the target's never-lifted failures.

The stall census is the clearest environment-specific result so far. Gripper closed on the cube with the cube resting on the table for 40 or more steps happens 0 times in 100 training episodes, but 3 times in 20 target episodes: ep6 for 339 steps, ep16 for 369 and ep18 for 262. Together these explain 2 of the 3 target failures and the very late success of ep18. In ep6 the average lift command over the stall (+2.7 mm/step) is almost exactly the estimated weight-equivalent of the target cube (1.5 × the 1.70 mm/step payload difference = 2.55). That is consistent with the cube rising 1 cm and sinking back. In ep16 and ep18 the stall-average command is negative, so I need to know whether the policy started out commanding a weak lift that failed, and only later drifted into pressing down. I will compare the first 25 steps after closing in target ep6, ep16 and ep18 with their training twins: cube height, finger opening, g2c_z, cube tilt, and the recorded vertical command with and without Fix A. If the onset shows positive commands below the heavy cube's weight-equivalent (about 2.5 mm/step) that would have lifted the light cube, the payload feed-forward is the right cause-level fix. Its size should then be judged by whether it pushes these onsets above threshold.

```python
for i in [16,18,6]:
    for nm,O,A in [('train',Otr,Atr),('target',Otg,Atg)]:
        X=O[i]; w_=X[:,56]-X[:,57]; c=grip_c(A[i,:,7])
        tk=np.where((np.arange(500)>60)&(w_<0.065)&(c>0.5))[0][0]
        S=X[tk-2:tk+30]; u0=uz(policy_act(Wor,S))*1e3; u1=uz(policy_act(WA,S))*1e3
        print(f"{nm} ep{i} close@{tk}: t+  cz      w      g2cz   tilt  uz_or  uz_fixA")
        for k in range(0,32,3):
            t=tk-2+k
            print(f"      {k-2:+3d} {X[t,2]:.4f} {w_[t]:.4f} {X[t,9]:+.4f} {tilt_deg(X[t,3:7]):5.1f} {u0[k]:+6.1f} {u1[k]:+6.1f}")
```