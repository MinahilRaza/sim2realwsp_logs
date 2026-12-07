HYPOTHESIS: The target gripper closes about 2.5x more slowly. The policy moves the arm on (lift and carry toward +y) on a fixed schedule about 9 steps after it commands "close", without waiting for the fingers to grip. In the target, the arm therefore drags or tips the carton while the gap is still about 0.06 m.

Run 45 shows this directly. In seed 0 the arm starts its +y carry 9–12 steps after the close command in both environments. In training the fingers are already closed by then (gap 0.037, grasp = 1). In the target the gap is still 0.059–0.052, and the carton tilts to 13°, then 26°, then 90°. Seed 10 is the same (the target lift starts at +9 with gap 0.045, no grasp). In the target successes (7, 15) and the late grasps (4, 17), the arm happened to dwell long enough for contact to form. So the cause is a mismatch between the policy's timing and the slower gripper. A good fix should make the arm's move-on depend on the gripper actually having closed. Next I will test causally whether the policy already reads the gripper state for this decision. In training rollouts, during the steps where the arm starts to move after closing (t0+6 to t0+14), I will replace the gripper position and velocity with target-like "still closing" values. I then measure how the intended grip-site motion changes, using a linear action→grip-site map fitted to the data. A clear reduction of the up/+y drive would show that gripper-state pathways exist that I can strengthen. No change would mean the timing comes from elsewhere, such as carton-relative position or joint velocities.

```python
W = current_weights()
# 1) linear model of eef motion: d_eef(t+1) = M*(0.05 a_t) + N*d_eef(t), fitted on train steps near grasp
Xs=[];Ys=[];closeT={}
for e in range(tr['obs'].shape[0]):
    t0=first_close(tr,e)
    if t0 is None or t0<15 or t0>440: continue
    closeT[e]=t0
    o=tr['obs'][e]; a=tr['actions'][e]; eef=o[:,49:52]
    for t in range(t0-10,t0+40):
        Xs.append(np.r_[0.05*np.clip(a[t,:7],-1,1), eef[t]-eef[t-1]]); Ys.append(eef[t+1]-eef[t])
Xs=np.array(Xs);Ys=np.array(Ys)
C,*_=lstsq(np.c_[Xs,np.ones(len(Xs))],Ys,rcond=None)
pred=np.c_[Xs,np.ones(len(Xs))]@C; r2=1-((Ys-pred)**2).sum(0)/((Ys-Ys.mean(0))**2).sum(0)
print('eef model R2 per axis',np.round(r2,3))
M=C[:7].T  # 3x7
def intended(a): return (M@(0.05*np.clip(a[...,:7],-1,1)).T).T*100  # cm per step
# 2) counterfactual on train obs at t0+6..t0+14
def set_grip(obs,gap,vel_total):
    o=obs.copy(); o[...,60]=gap/2; o[...,61]=-gap/2; o[...,62]=-vel_total/2; o[...,63]=vel_total/2; return o
rows=[]
for e,t0 in closeT.items():
    o=tr['obs'][e,t0+6:t0+15]
    a_orig=policy_act(W,o)
    for gap,v in [(0.059,0.048),(0.065,0.048),(0.059,0.0)]:
        a_cf=policy_act(W,set_grip(o,gap,v))
        rows.append((gap,v,intended(a_orig).mean(0),intended(a_cf).mean(0), a_orig[:,7].mean(), a_cf[:,7].mean()))
for gap,v in [(0.059,0.048),(0.065,0.048),(0.059,0.0)]:
    R=[r for r in rows if r[0]==gap and r[1]==v]
    io=np.mean([r[2] for r in R],0); ic=np.mean([r[3] for r in R],0)
    print(f"gap {gap} vel {v}: intended eef cm/step orig {np.round(io,3)} -> cf {np.round(ic,3)}; a7 {np.mean([r[4] for r in R]):+.2f}->{np.mean([r[5] for r in R]):+.2f}")
# actual gripper obs in train at t0+6..14 for reference
gg=np.array([tr['obs'][e,t0+6:t0+15,60]-tr['obs'][e,t0+6:t0+15,61] for e,t0 in closeT.items()])
vv=np.array([tr['obs'][e,t0+6:t0+15,62]-tr['obs'][e,t0+6:t0+15,63] for e,t0 in closeT.items()])
print('train actual gap mean',gg.mean().round(4),'vel mean',vv.mean().round(4))
```