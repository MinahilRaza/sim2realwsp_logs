HYPOTHESIS: The target cube is about 3x heavier. With grip force saturated, diagonal (30-45° misaligned) grasps slip out, so target episodes need several grasp attempts. Episodes fail when an attempt ends in a deadlock (closed on nothing, or pressing a tilted cube) from which the policy does not re-try.

The wrist counterfactual rules out a yaw-alignment fix. The policy holds joint 7 with a stiff learned position loop: q7 has a normalisation sd of only 0.022 rad (1.2°), and even a 10° rotation drives a6 to saturation (±1). It also changes the other arm actions by 0.56-0.70 (typical |a| is 0.40) and the gripper action by 0.45-0.85. Wrist alignment would therefore need the network's whole wrist-yaw input pathway removed and replaced by a hand-built controller, which cannot be validated without a simulator; I set it aside as too risky. Since grip force cannot be increased either, the remaining lever is how the policy recovers from failed grasps: the target successes in the diagonal bin (ep0, ep8, ep18) all come from re-grasps. I will look at the never-lifted target episodes ep15 and ep16, and at the deadlocks in training failures, to see what state the policy gets stuck in. If they are closed-empty hovers or pressing stalls with a7 > 0, a targeted change that makes the policy re-open in those states would give extra attempts, helping both environments without touching normal grasps.

```python
for i in [15,16]:
    X=Otg[i]; c=grip_c(Atg[i,:,7]); r=relyaw_series(X); tl=tilt_deg(X[:,3:7])
    print(f"TARGET ep{i}:  t   cz     ez     g2c_z   d      w      a7    c    uz    tilt  relyaw")
    for t in list(range(80,200,8))+list(range(200,500,30)):
        d=np.linalg.norm(X[t,7:10])
        print(f"   {t:3d} {X[t,2]:.4f} {X[t,47]:.4f} {X[t,9]:+.4f} {d:.4f} {X[t,56]-X[t,57]:.4f} {Atg[i,t,7]:+.2f} {c[t]:+.1f} {uz(Atg[i,t:t+1])[0]*1e3:+6.1f} {tl[t]:5.1f} {r[t]:+6.1f}")
```