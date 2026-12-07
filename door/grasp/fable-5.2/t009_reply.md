HYPOTHESIS: The gripper is weaker in the target: under the same close command the fingers' closing speed saturates at about 0.050 m/s (training keeps accelerating to 0.065 m/s and beyond), which looks like a much lower finger force limit, so the fingers can no longer clamp the handle and are pushed open by it.

The full-precision first steps settle where the environments differ. In every matched pair where the gripper is commanded closed for two consecutive steps, the target finger moves less and then holds a constant speed of 0.0503 / 0.0485 m/s, while the training finger keeps speeding up (0.056, 0.061, 0.065); pairs where the command alternates stay identical. A speed plateau under a sustained command is what a force cap produces, and it matches the static picture of finger 0 being pushed to its open limit by the handle. The gripper responds to the sign of a[7] in fixed increments, so I should confirm that magnitude does not matter and reconstruct the commanded opening over time. Next I will check finger speed limits across all data, rebuild the integrated gripper command, and compare the approach and grasp phases of the failing target episodes (1, 5, 14) with their training twins to see how the weaker gripper actually leads to failure: late opening or closing on approach, or loss of the handle during turn and pull.

```python
np.set_printoptions(precision=4, suppress=True, linewidth=220)
# finger speed statistics
for name,O in [('train',To),('target',Go)]:
    v0 = O[:,:,62]; v1 = O[:,:,63]
    print(name, 'finger0 vel min/max', v0.min().round(4), v0.max().round(4), ' finger1 vel min/max', v1.min().round(4), v1.max().round(4),
          ' q99.9 |v0|', np.quantile(np.abs(v0),0.999).round(4), ' q99 |v0|', np.quantile(np.abs(v0),0.99).round(4))
# histogram of |v0| above 0.04
for name,O in [('train',To),('target',Go)]:
    v0 = np.abs(O[:,:,62]).ravel()
    h,_ = np.histogram(v0, bins=[0.03,0.04,0.045,0.049,0.051,0.055,0.06,0.07,0.08,0.1,0.2])
    print(name, 'hist |v0| bins [0.03,0.04,0.045,0.049,0.051,0.055,0.06,0.07,0.08,0.1,0.2]:', h, ' per-episode-normalised', (h/O.shape[0]).round(1))

# reconstruct gripper command: c_{t+1} = clip(c_t + s*sign(a7_t), -1, 1); +1 = closed
def cmd(A, s=0.2):
    c = np.zeros(A.shape[:2]+ (1,))[:,:,0]
    cur = np.zeros(A.shape[0])
    for t in range(A.shape[1]):
        cur = np.clip(cur + s*np.sign(A[:,t,7]), -1, 1)
        c[:,t] = cur
    return c
c_tr = cmd(Ta); c_tg = cmd(Ga)
# check: implied finger0 target = 0.02 - 0.02*c ; compare with finger pos in free space early
e=2
print('ep2 train  cmd->f0 target', (0.02-0.02*c_tr[e,:12]).round(4)); print('ep2 train  f0 at t+1     ', To[e,1:13,60].round(4))
print('ep2 target cmd->f0 target', (0.02-0.02*c_tg[e,:12]).round(4)); print('ep2 target f0 at t+1     ', Go[e,1:13,60].round(4))
ts = [20,40,60,80,100,120,140,160,180,200,250,300,400,499]
print('mean cmd (train20) at', ts, c_tr[:20][:,ts].mean(0).round(2))
print('mean cmd (target)  at', ts, c_tg[:,ts].mean(0).round(2))
print('mean width (train20)', (To[:20][:,ts,60]-To[:20][:,ts,61]).mean(0).round(3))
print('mean width (target) ', (Go[:,ts,60]-Go[:,ts,61]).mean(0).round(3))
```