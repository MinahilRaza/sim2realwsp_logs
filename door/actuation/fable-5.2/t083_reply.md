HYPOTHESIS: In the target environment the arm's joint actuation is weaker and delayed (the same command gives about 1/1.54 of the training joint motion, roughly two steps late), so the handle-turning push from joint 1 is backed off by the policy's posture schedule before the latch releases at about 1.2 rad, and the handle stalls at 1.0-1.16 rad.

Run 82 gives the headline picture: 94/100 in training and 11/20 in the target, and the target successes open the door 70-130 steps later than their matched training episodes, which fits slower actuation. Eight of the nine target failures are handle stalls at 1.03-1.16 rad with joint 1 over-travelled to 1.13-1.17 rad (training maximum 0.95), and one (episode 9) is the approach failure that also occurs in training. One thing I have not accounted for in the notes is episode 11, which fails in both environments: in the target it is a handle stall, but its training failure is not in my list of approach failures. I will look at training episode 11 to see whether it is the same stall mechanism occurring in training for a hard placement. If so, it is direct evidence that the stall is a margin problem of the policy that the target environment makes worse, and the edit should help there too. I will print its handle, hinge, joint-1 and a1 trajectory and what the edited policy commands in the same states. A stall near 1.1 rad with a1 ramping down would confirm it; a different pattern means it is a separate failure type that the edit does not address.

```python
import numpy as np
tr = np.load("/data/train_rollouts.npz"); tg = np.load("/data/target_rollouts.npz")
orig = {n: load_original(n) for n in NAMES}; cur = current_weights()

def show(D, i, name, steps):
    o = D["obs"][i]
    a_o = policy_forward(orig, o)[-1]; a_e = policy_forward(cur, o)[-1]
    print(f"\n{name} ep {i}: success {bool(D['success'][i])}, return {D['episode_return'][i]:.1f}, handle max {np.abs(o[:,13]).max():.3f}, hinge end {o[-1,6]:.3f}, q1 max {o[:,15].max():.3f}")
    print(" step  dist   handle  hinge   q0     q1     q2     q3   | a0   a1(pre)  a2    a3    a5    a7  | a1 edited(pre)  grip")
    for t in steps:
        d = np.linalg.norm(o[t, 10:13])
        print(f" {t:4d}  {d:.3f}  {abs(o[t,13]):.3f}  {o[t,6]:+.3f}  {o[t,14]:+.2f}  {o[t,15]:+.2f}  {o[t,16]:+.2f}  {o[t,17]:+.2f} | "
              f"{np.clip(a_o[t,0],-1,1):+.2f} {a_o[t,1]:+.2f}  {np.clip(a_o[t,2],-1,1):+.2f} {np.clip(a_o[t,3],-1,1):+.2f} {np.clip(a_o[t,5],-1,1):+.2f} {np.clip(a_o[t,7],-1,1):+.2f} | {a_e[t,1]:+.2f}   {o[t,60]:+.4f}")

steps = [40, 60, 80, 100, 110, 120, 130, 140, 150, 160, 180, 200, 250, 300, 400, 499]
show(tr, 11, "TRAIN", steps)
show(tg, 11, "TARGET", steps)

# all training failures: classify
print("\ntraining failures:")
for i in np.where(~tr["success"].astype(bool))[0]:
    o = tr["obs"][i]
    print(f"  ep {i:3d}: handle max {np.abs(o[:,13]).max():.3f}, hinge max {o[:,6].max():.3f}, hinge end {o[-1,6]:.3f}, min dist {np.linalg.norm(o[:,10:13],axis=-1).min():.3f}, q1 max {o[:,15].max():.3f}")
# door rotation proxy for ep 11 vs others (handle_pos - door_pos direction)
v = tr["obs"][:, 0, 3:5] - tr["obs"][:, 0, 0:2]
ang = np.arctan2(v[:, 1], v[:, 0])
print("\ndoor yaw proxy (rad) first 20:", np.round(ang[:20] - np.median(ang), 3))
print("rank of ep 11 among 100:", int((ang < ang[11]).sum()), "| eps 5, 14 ranks:", int((ang < ang[5]).sum()), int((ang < ang[14]).sum()))
```