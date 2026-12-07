HYPOTHESIS: The target gripper's integrated command runs about 3x slower, while the policy times its gripper commands for the fast gripper. After its close command, the policy lifts and carries on an internal clock driven by arm-state cues (about 6–8 steps), not on finger closure. In the target the fingers need about 13 steps to reach the carton, so it moves with open fingers and tips it. On release, the matching lag makes it let go too late along the -x sweep.

Run 101 overturns my run-98 reading. For the 8 seeds whose first sustained close falls on the same step in both environments, the 15 steps before the close are identical: all a7 negative, gap 8.0 cm throughout, and the same hand height. Training's median "pre-closing" came from other episodes. So these seeds are a clean natural experiment: everything matches until the close, and only the gripper's speed differs afterwards. Training grasps all of them; the target fails 0, 3 and 18.

Combined with run 96 (E1 barely delays the lift and carry at steps 7–8) and run 100 (finger velocity hardly affects the gripper drive), the evidence says the closing failure is a timing mismatch that E1 cannot fix. The natural cause-level remedy is a close lead: issue the close earlier in the approach, so contact arrives when the policy's clock expects it. That mirrors the release lead.

This run looks for a clean gate for that lead, as unit 235 is for release. I score every second-layer unit for selectivity. It should be high (or low) in the window 10 to 4 steps before the first close, and outside that range everywhere else: early reach, carry, release, post-release (excluding the closing period itself). The test is whether any unit separates the pre-close window from all other phases with a large margin. If none does, the close lead would need a gated override instead.

```python
win=[];oth=[]
for nm,d,eps in [('TRAIN',tr,range(100)),('TARGET',tg,range(20))]:
    for e in eps:
        tc=first_close(d,e)
        if tc<20: continue
        h1=H1[(nm,e)]
        win.append(h1[tc-10:tc-3])
        m=np.ones(500,bool); m[max(tc-15,0):min(tc+40,500)]=False; m[:3]=False
        oth.append(h1[m])
Wn=np.concatenate(win); On=np.concatenate(oth)
res=[]
for u in range(256):
    for sgn in [1,-1]:
        a=sgn*Wn[:,u]; b=sgn*On[:,u]
        res.append((np.percentile(a,25)-np.percentile(b,99), u, sgn, np.median(a), np.percentile(a,10), np.percentile(b,95), np.percentile(b,99), np.mean(b>np.percentile(a,25))))
res.sort(reverse=True)
print("top selective units for pre-close window (score = p25(window) - p99(elsewhere)):")
for r in res[:12]:
    print(f"  u{r[1]:3d} sign {r[2]:+d} score {r[0]:+.2f} | window med {r[3]:+.2f} p10 {r[4]:+.2f} | elsewhere p95 {r[5]:+.2f} p99 {r[6]:+.2f} frac elsewhere above window p25 {r[7]:.4f} | W2[7,u] {W0o['W2'][7,r[1]]:+.2f}")
```