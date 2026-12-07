HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50, critically damped) plus about 2 steps of action latency, so the arm still sweeps its learned turning path at about 0.75 times training speed but presses on the lever with only about half the force. The handle therefore turns at only 0.5–0.64 times training speed, the hand slides ahead of the lever, the posture leads the handle, and the policy reads that lead as turn completion and stops pushing before the latch.

The last run quantified the speed mismatch. From handle 0.5 to 0.9, all arm joints in target move at 0.72–0.79 times their training speed, including joint 1 (j1 4.5e-3 vs 6.27e-3 rad/step, j5 4.3e-3 vs 5.58e-3). That matches the free-space speed ratio predicted by the servo model (0.72). The handle, however, turns at only 0.64 (successes) and 0.50 (failures) times training rate.

So the arm is not blocked by the lever. It moves almost as in free space, and how fast the handle turns depends on how hard the hand presses.

The policy does correct posture lead somewhat: d a0/d lead is about −0.65 and d a5/d lead about −0.3 per handle-equivalent radian. That is weak compared with the 0.25–0.5 rad leads seen in failures.

To compare fixes with a physical metric, I will compute the commanded end-effector acceleration J·(kp·0.05·a), which is proportional to contact force. I project it onto the lever's motion direction (from the handle site's motion, about (0.57, 0, −0.82)) and onto the perpendicular directions, at recorded turn states. Comparing training, target-original and target-edited tells how much useful push each edit restores, and whether it mainly adds sliding along the path.

```python
tl_dir = np.mean(d,0); tl_dir = tl_dir/np.linalg.norm(tl_dir)   # lever-tip motion direction (train), from run 47 'd'
print('lever tangent dir', np.round(tl_dir,3))
Jp = JK['turn'][0:3]
def push_stats(Wd, S, kp, label):
    a = np.clip(raw_act(Wd, S), -1, 1)[:, :7]
    acc = (kp*0.05*a) @ Jp.T            # commanded free-space eef accel (m/s^2-ish units)
    along = acc @ tl_dir; perp = np.linalg.norm(acc - along[:,None]*tl_dir[None], axis=1)
    contrib = (kp*0.05*a) * (Jp.T @ tl_dir)[None]     # per-joint contribution to the push along lever tangent
    print(f'{label:28s} push along lever {along.mean():.3f}  perp {perp.mean():.3f}  per-joint {np.round(contrib.mean(0),3)}')
    return along.mean()
print('J^T t (push per unit joint accel):', np.round(Jp.T@tl_dir,3))
p_tr = push_stats(Wo, pre_tr, 45, 'train, orig policy, kp45')
p_tg = push_stats(Wo, pre_tg, 25, 'target, orig, kp25')
for name in ['k=sqrt2+vel.5', 'k=2(j0-3,5)+vel.5', 'k=2+vel.5', 'vel.5']:
    push_stats(CANDS[name], pre_tg, 25, 'target, '+name)
```