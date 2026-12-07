HYPOTHESIS: The target gripper's integrated command runs about 3x slower. On release, cartons are let go about 13 steps late along the -x sweep. On closing, the fingers need about 14 steps to reach the carton instead of about 6, and the arm's brake reads finger speed, so it is weak; the hand keeps moving (carrying +y and descending) while the fingers are still open and bumps the carton over before two-pad contact.

Run 89 was only partly informative. My close-command detector picked the last close before step 200 for episodes that never grasp, which can be a late re-attempt after the carton had already tipped. The 12-step window also mixes in steps where the recorded trajectory has already diverged.

Even so, in seeds 9, 18, 21 and 22 E1 cut the strong target +y carry drive during closing, by roughly 15–55% at k=3. Over these windows the target hand is still descending where training is already lifting. That fits the picture that the policy's arm timing assumes the fingers finish within about 6 steps.

This run makes a cleaner comparison. I take the first sustained close command (a7>0 for at least 4 steps) and average the hand motion per step over the first 6 steps after it. These steps come before much closed-loop divergence. I express the motion in the gripper frame: finger axis, approach axis, and the third axis. I compare training-original, target-original, and target with E1 at k=2.5.

E1 is confirmed as restoring the brake if, at matched early closing steps, target-E1 per-step motion sits much closer to training than target-original does, especially along the carry/finger axis in the failing seeds. If E1 barely changes these first steps, the brake is not the main lever and a different closing fix is needed.

```python
def quat2R(q):
    x,y,z,w=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def first_close(d,e):
    a7=d['actions'][e][:,7]
    for t in range(20,495):
        if np.all(a7[t:t+4]>0) and a7[t-1]<=0: return t
    return -1
def step_motion_gframe(W,o,ts):
    a=policy_act(W,o[ts]); out=[]
    for i,t in enumerate(ts):
        dw=0.05*a[i,:7]@J.T*100; R=quat2R(o[t,52:56]); out.append(R.T@dw)
    return np.array(out)   # cm/step in gripper frame (gx, gy=finger axis, gz=approach)
rows=[]
print("seed succ | train-orig gframe cm/step | target orig | target E1k2.5   (mean over steps 1-6 after first close)  | world +y: tr/orig/E1")
for e,s in enumerate(tseeds):
    tc=first_close(tg,e); tct=first_close(tr,int(s))
    if tc<0 or tct<0: continue
    o=tg['obs'][e]; ot=tr['obs'][int(s)]
    ts=np.arange(tc+1,tc+7); tst=np.arange(tct+1,tct+7)
    mt=step_motion_gframe(W0o,ot,tst).mean(0); mo=step_motion_gframe(W0o,o,ts).mean(0); me=step_motion_gframe(WEk[2.5],o,ts).mean(0)
    wy=lambda W,oo,tt: (0.05*policy_act(W,oo[tt])[:,:7]@J.T*100).mean(0)[1]
    f=lambda v: f"({v[0]:+.2f},{v[1]:+.2f},{v[2]:+.2f})"
    rows.append((int(s),int(tg['success'][e]),mt,mo,me))
    print(f"{s:3d} {int(tg['success'][e])} | {f(mt)} | {f(mo)} | {f(me)} | {wy(W0o,ot,tst):+.2f}/{wy(W0o,o,ts):+.2f}/{wy(WEk[2.5],o,ts):+.2f}  tc tr {tct} tg {tc}")
R_=np.array([np.r_[r[2],r[3],r[4]] for r in rows])
print("mean |target-train| orig:",np.round(np.abs(R_[:,3:6]-R_[:,0:3]).mean(0),2)," E1:",np.round(np.abs(R_[:,6:9]-R_[:,0:3]).mean(0),2))
```