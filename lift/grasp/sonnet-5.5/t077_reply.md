HYPOTHESIS: the avoidable failures are grasps that are acquired badly and then compounded: tilt precursors before drops (71% of drop windows have tilt > 6° vs 17% in ordinary holds; 47% have gz < −1 cm vs 11%), cube lost, policy frozen. A dedicated "cube far below, so open" gate (B) is safe, but a close-delay gate is not.

One target-specific failure remains unexplained. In ep 6 the grasp is high (gz ≈ −1.1 cm), the fingers hold the cube (fs ≈ 49 mm), but the cube rises only 6 mm in 400 steps while the arm is active (|a| ≈ 0.34). The question is whether the policy there outputs lift-like actions that are physically blocked (a friction or contact effect, nothing to fix in the weights) or non-lift actions (a policy fault I could fix). I'll compare ep 6's recorded arm actions in this phase with the typical lift-phase actions of successful train episodes. I'll compare both the direction (cosine) and the size, and I'll also look at which inputs differ.

```python
# typical lift action: successful train eps, steps first_lift-6 .. first_lift+3 (arm lifting cube)
lift_acts=[]; lift_obs=[]
for e in range(100):
    tl_=int(ci_tr.first_lift[e])
    if TR_S[e] and ci_tr.clean[e] and 10<tl_<480:
        lift_acts.append(TR_A[e,tl_-6:tl_+3,:7].mean(0)); lift_obs.append(TR_O[e,tl_-6:tl_+3])
lift_acts=np.array(lift_acts); mean_lift=lift_acts.mean(0)
print('typical lift arm action (mean over train clean eps):', mean_lift.round(2), ' |.|=%.2f'%np.linalg.norm(mean_lift), ' std across eps', lift_acts.std(0).round(2))
cosf=lambda a,b: float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9))
for e,(lo,hi) in {6:(110,200),16:(110,200),15:(100,140)}.items():
    a=TG_A[e,lo:hi,:7]; m=a.mean(0)
    cs=[cosf(a[i],mean_lift) for i in range(len(a))]
    print(f'target ep{e} steps {lo}-{hi}: mean arm action {m.round(2)} |.|={np.linalg.norm(m):.2f}; mean cos to typical lift {np.mean(cs):.2f}; frac cos>0.5 {np.mean(np.array(cs)>0.5):.2f}; std over time {a.std(0).round(2)}')
# does eef z move? eef z rise over those windows
for e,(lo,hi) in {6:(110,200),16:(110,200)}.items():
    print(f' ep{e} eef z {TG_O[e,lo,47]:.3f}->{TG_O[e,hi,47]:.3f} ; cube z {TG_O[e,lo,2]:.3f}->{TG_O[e,hi,2]:.3f}; joint_vel mean|.| {np.abs(TG_O[e,lo:hi,31:38]).mean():.3f}')
# policy action in ep6 state if gz perceived as 0 (i.e. gripper at cube centre): is the lift triggered by gz?
x6 = normalize(TG_O[6,150:151]).copy()
for gzv in [-0.011,-0.005,0.0,0.005]:
    xx=x6.copy(); xx[0,9]=(gzv-mu[9])/s_[9]; a=act_x(xx)[0][0]
    print(f' ep6 t=150 with gz={gzv*100:+.1f}cm: a7 {a[7]:+.2f} arm {a[:7].round(2)} cos to lift {cosf(a[:7],mean_lift):.2f}')
a=act_x(x6)[0][0]; print(' ep6 t=150 actual: a7 %+.2f cos to lift %.2f'%(a[7], cosf(a[:7],mean_lift)))
# what are the biggest input deviations (normalized) in ep6 hold vs typical hold?
xh = normalize(TG_O[6,120:300]).mean(0); xb = normalize(TR_O[:,200:300].reshape(-1,60)).mean(0)
dev = xh-xb; top=np.argsort(-np.abs(dev))[:8]; print('ep6 hold inputs vs typical hold (norm units):', [(nm(i), round(float(dev[i]),2)) for i in top])
```