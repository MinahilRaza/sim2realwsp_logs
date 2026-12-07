HYPOTHESIS: The target gripper's integrated command runs about 3x slower. The policy's gripper timing assumes the fingers reach the carton about 6 steps after the close command and release about 5 steps after the open command; in the target they need about 14 and 16–22. It therefore lifts or carries with open fingers, tipping the carton, and lets go too late along the -x sweep.

Run 97 has two findings:
- Unit 215 is not a usable close-lead gate. It is above -0.5 in 40–50% of carry and post-release steps, so gating a close shift on it would risk re-grasping the carton after release.
- In training the a7 pre-activation flickers around zero for about 20 steps before the sustained close (median -0.3 to -0.6, 90th percentile +0.9 to +1.6). The fast gripper therefore gets brief close pulses during the approach. In the target, z7 is lower over that stretch (median -0.9 to -0.3, 90th percentile near 0).

If those training pulses pre-close the fingers during the approach, the policy's ~6-step contact timing partly relies on fingers that are already closing. In the target, the fingers start fully open.

This run checks whether training's gap at the first sustained close is already below fully open, against 7.7–8.0 cm in the target. It also measures the margins a uniform positive a7 bias (an earlier close) would have to respect:
- z7 over the early reach phase;
- z7 with the current edit after release, when the hand is within 10 cm of the carton.

If training cartons are already pinched before the close, and the margins leave room, a modest close-side bias is a candidate second fix. If not, the close lead must be gated or dropped.

```python
G=[];Gt=[]
for nm,d,eps,lst in [('TRAIN',tr,range(100),G),('TARGET',tg,range(20),Gt)]:
    reach_z=[]; post_near=[]
    for e in eps:
        tc=first_close(d,e)
        if tc<0: continue
        o=d['obs'][e]; lst.append(gap(o[tc])*100)
        _,_,_,_,h1,_=policy_forward(W0o,o); z7=h1@W0o['W2'][7]+W0o['b2'][7]
        _,_,_,_,h1c,outc=policy_forward(WC,o); z7c=h1c@WC['W2'][7]+WC['b2'][7]
        if tc>25: reach_z+=list(z7[5:tc-20])
        a,ph=d['actions'][e],d['phases'][e]; t0=open_cmd(o,a,ph)
        if t0>0:
            tf=finger_open_step(o,t0)
            if tf>0:
                ts=np.arange(tf+5,500); dist=np.linalg.norm(o[ts,7:10]-o[ts,49:52],axis=1)
                post_near+=list(z7c[ts[dist<0.10]])
    reach_z=np.array(reach_z); post_near=np.array(post_near)
    print(f"{nm}: gap at first sustained close (cm) p10/50/90 {np.round(np.percentile(lst,[10,50,90]),2)}")
    print(f"   reach-phase z7 (orig) p50 {np.median(reach_z):+.2f} p90 {np.percentile(reach_z,90):+.2f} p99 {np.percentile(reach_z,99):+.2f} frac>0 {np.mean(reach_z>0):.3f}")
    if len(post_near): print(f"   post-release z7 (current edit) with hand<10cm of carton: n {len(post_near)} p50 {np.median(post_near):+.2f} p99 {np.percentile(post_near,99):+.2f} frac>-0.5 {np.mean(post_near>-0.5):.3f}")
# training gap trajectory in the 20 steps before first close
Gm=[]
for e in range(100):
    tc=first_close(tr,e)
    if tc>22: Gm.append(gap(tr['obs'][e][tc-20:tc+8])*100)
print("TRAIN median gap t-20..t+7:",np.round(np.median(Gm,0),2))
Gm=[]
for e in range(20):
    tc=first_close(tg,e)
    if tc>22: Gm.append(gap(tg['obs'][e][tc-20:tc+8])*100)
print("TARGET median gap t-20..t+7:",np.round(np.median(Gm,0),2))
```