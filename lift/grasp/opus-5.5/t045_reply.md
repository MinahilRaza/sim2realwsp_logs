HYPOTHESIS: The target cube is about 3x heavier. Its main effect on the failures is at the grasp: the heavier cube barely tilts when the fingers brush it during the descent. The policy's gripper decision (a7 hovering near 0, with the gripper integrating sign(a7)) then tips to "close" too early, the grasp lands above the cube centre, and the policy stalls in an unfamiliar high-grasp state. The weak lift force is a secondary effect.

The step-by-step trace shows the two environments diverge at t = 84-85. In training, the finger contact tilts the cube slightly (quat y about -0.003) and a7 stays negative, so the gripper keeps descending until the grip site is 0.8 cm below the cube centre before closing. In the target the cube does not tilt, a7 becomes slightly positive (+0.01 to +0.27), and the gripper starts closing at t = 85. It ends up gripping 1.1 cm above the cube centre (g2c_z -0.011). After that the lift command chatters between +20 and -20 mm/step, and the cube only creeps up to .831 and stalls. So the key question is whether early, high grasps are systematic in the target or a one-off. I will measure, for all 20 matched pairs plus the 100 training episodes, the grasp height (g2c_z) when the gripper starts closing and when it makes contact, the step it closes, and the lift-off time. If the target grasps are systematically higher or earlier, and the slow or failed target episodes are the high-grasp ones, the cause is the grasp decision, and the fix should target the gripper-closing pathway rather than (or as well as) the lift force.

```python
def grasp_stats(O, i):
    X=O[i]; w=X[:,56]-X[:,57]; cz=X[:,2]
    t_open = np.argmax(w>0.075) if (w>0.075).any() else 0
    after = np.arange(500)>t_open
    tc = np.where(after & (w<0.074))[0]; tc = tc[0] if len(tc) else -1
    tk = np.where(after & (w<0.055))[0]; tk = tk[0] if len(tk) else -1
    tl = np.where(cz>0.84)[0]; tl = tl[0] if len(tl) else -1
    return tc, X[tc,9] if tc>=0 else np.nan, tk, X[tk,9] if tk>=0 else np.nan, tl, w[tk+5] if tk>=0 else np.nan
print(" ep | train: tclose g2cz@close tcontact g2cz@contact tlift w | target: same")
for i in range(20):
    a=grasp_stats(Otr,i); b=grasp_stats(Otg,i)
    print(f"{i:3d} | {a[0]:4d} {a[1]:+.4f} {a[2]:4d} {a[3]:+.4f} {a[4]:4d} {a[5]:.4f} | {b[0]:4d} {b[1]:+.4f} {b[2]:4d} {b[3]:+.4f} {b[4]:4d} {b[5]:.4f}  {'FAIL' if not tg['success'][i] else ''}")
S=np.array([grasp_stats(Otr,i) for i in range(100)])
print("train100 g2cz@contact mean %.4f sd %.4f min %.4f max %.4f; tlift med %d" % (np.nanmean(S[:,3]),np.nanstd(S[:,3]),np.nanmin(S[:,3]),np.nanmax(S[:,3]),np.median(S[:,4])))
T=np.array([grasp_stats(Otg,i) for i in range(20)])
print("target20 g2cz@contact mean %.4f sd %.4f; first20 train mean %.4f" % (np.nanmean(T[:,3]),np.nanstd(T[:,3]),np.nanmean(S[:20,3])))
```