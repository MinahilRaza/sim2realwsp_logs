HYPOTHESIS: The target pot is ~20% larger (handles 1.4 cm further out, 2.8 cm higher). The policy has no feedback on handle height: its vertical motion is scheduled by its proprioceptive (joint-angle) state and by the outward g2h error. So it descends to the training height and position, wedges on the higher rim/loop without closing, and later lifts the bottom only marginally.

Run 45 localizes the pathways:
- **Goal signal:** carried almost entirely by gripper_to_handle (g2h: out gain 0.25-0.48, lat 0.21-0.44). Its vertical component has no effect on vertical motion (≈0) but does drive the gripper-close command (+4.5 to +6.8 per m).
- **Robot's own position:** carried by the joint inputs, mostly the cos/sin features rather than raw joint_pos. eef_pos and handle_xpos are nearly ignored (gains ≤0.04).

So the policy knows where it is through joint angles, and descends according to a learned schedule rather than to the handle height. To see how the descent is organized and where the target trajectory diverges, I will print median grip-site trajectories relative to the handle (pot frame), plus absolute eef height, over steps 0-80. I do this for training, target successes and target failures. I expect training to descend onto the bar from above-inside, and target failures to stop at the rim, ~2.8 cm higher than the bar's training-relative pose.

```python
def rel_all(O, r): 
    n = O.shape[:2]; return potframe(O, r)
steps = [0,5,10,15,20,25,30,35,40,50,60,80]
for r in (0,1):
    Rtr = potframe(Otr, r); Rtg = potframe(Otg, r)
    ztr = Otr[..., cs[r][3]][..., 2]; ztg = Otg[..., cs[r][3]][..., 2]
    print(f"robot{r}: median rel (out,lat,up cm) and eef z (cm above 0.80) ; grip action")
    for t in steps:
        f = lambda R, m: np.round(np.median(R[m, t]*100, 0), 1)
        print(f" t={t:3d} TRAIN {f(Rtr, slice(None))} z{np.median(ztr[:,t]-0.8)*100:5.1f} g{np.median(Atr[:,t,8*r+7]):5.2f} | "
              f"TGT succ {f(Rtg, S_tg)} z{np.median(ztg[S_tg,t]-0.8)*100:5.1f} g{np.median(Atg[S_tg,t,8*r+7]):5.2f} | "
              f"TGT fail {f(Rtg, ~S_tg)} z{np.median(ztg[~S_tg,t]-0.8)*100:5.1f} g{np.median(Atg[~S_tg,t,8*r+7]):5.2f}")
```