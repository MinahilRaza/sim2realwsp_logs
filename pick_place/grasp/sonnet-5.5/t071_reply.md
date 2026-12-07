HYPOTHESIS: The target gripper's command slews about 3x more slowly. Grasps fail because the arm moves during the longer closing (E1 restores the finger-velocity brake). Releases come about 17 steps after the command instead of about 5, so the carton travels an extra ~(−0.06, +0.02) m, mainly toward the −x edge. A y-keyed release lead through unit 235 (R235) offsets this without the height-triggered false opens of unit 76.

Unit 235 is clean at grasp: −0.88 to −0.98 during closing in both environments, so R235 does not change close timing in the target (shift 0, all cases). It only delays a few training closes, where its approach activity reaches p90 −0.19. With R235 (weight −1.0) the open command moves from a median carton y of 0.105 to 0.040, with p10 0.001 and only two cases below −0.02. In the target the carton travels about +0.07 m in y during the 17-step dead time (consistent over all 8 measured releases), so even those early commands should release at y ≈ +0.03 to +0.11, over or at the compartment's inner wall. Before settling on R235 I want two more checks. First, how strongly to weight it: compare readout weights −0.7, −1.0 and −1.3, and R76, by the carton y at the new open command (p1, p5, p10, median) and the number of steps gained. Second, whether E1's sideways counter-push hurts the target episodes that currently grasp cleanly (seeds 1, 13, 7, 11, 12, 5). I will print the bias-corrected finger-axis drift for each episode, original vs E1. Regressions on currently clean grasps would mean E1 needs a softer k or a complementary change.

```python
open('/work/notes.md','a').write("""- Finger axis = gripper-frame y (carton offset std 0.6cm at grasp), approach = gripper z (run 62). E1 removes +y carry onset but reverses finger-axis drift (+2.2cm mean) (run 62).
- Target closing failure patterns (run 63): early carry (s0,9,10,14,18 fail), descent tilt (s3,21,22), grasp ok (others).
- Arm outputs saturated 55-65% -> global arm slow-down not feasible (run 64).
- Release lead candidates: unit 76 (late-carry, height-sensitive, rises ~t-21): R76 lead ~9 but 5/67 train spurious mid-path opens (run 67-68).
  unit 235 (carton-y detector, -0.99 at y=-0.15 -> +0.98 at y=0.15, armeff 0.006, -0.9 during closing): R235 dw=-1 base -0.99: open cmd carton y median 0.105->0.040 (run 70).
- Target dead-time drift open->release mean (-0.10,+0.07) m over 8 successes; train (-0.04,+0.05).
""")
def open_y_stats(Wx):
    ys=[];leads=[]
    for e in range(100):
        o=tr['obs'][e]; gs=tr['phase_first_step'][e,1]; to=first_open_after_carry(tr,e)
        if to is None or gs<0: continue
        c=tr['phase_first_step'][e,3] if tr['phase_first_step'][e,3]>=0 else tr['phase_first_step'][e,2]
        p0=out_pre(W,o)[:,7]; p1=out_pre(Wx,o)[:,7]; a=open_cmd(p0,max(c-30,gs+5)); b=open_cmd(p1,max(c-30,gs+5))
        if a is None or b is None: continue
        ys.append(o[b,8]); leads.append(a-b)
    ys=np.array(ys); return np.percentile(ys,[1,5,10,50]), np.median(leads), np.percentile(leads,90)
for nm,Wx in [('E1',WE1),('R235 -0.7',make_R(WE1,235,-0.7,-0.99)),('R235 -1.0',WC2),('R235 -1.3',make_R(WE1,235,-1.3,-0.99)),('R76 -1.0',WC)]:
    ys,lm,l90=open_y_stats(Wx); print(f"{nm}: carton y at open cmd p1/p5/p10/median {np.round(ys,3)} lead median {lm:.0f} p90 {l90:.0f}")
print('per-episode finger-axis (gripper y) corrected drift t0->+14 cm: orig vs E1')
for i in range(20):
    t0=first_close(tg,i); o=tg['obs'][i]
    if t0 is None or (o[t0,60]-o[t0,61])<0.06: continue
    act=(o[t0+14,49:52]-o[t0,49:52])*100; R_=quat2mat(o[t0,52:56])
    g0=R_.T@act; g1=R_.T@(act+drift(WE1,o[t0:t0+15],n=15)[-1]-drift(W,o[t0:t0+15],n=15)[-1])
    print(f" s{tg['seed'][i]:2d} succ{int(tg['success'][i])} orig {np.round(g0,1)} E1 {np.round(g1,1)}")
```