HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.5 vs 1); the policy's learned velocity-damping terms are tuned for the critically damped arm and are ~2 action-units/(rad/s) too weak per robot0 joint, so robot0 overshoots and knocks/tilts the pot.

The built pathway behaves as designed: the robot0 joint slopes rose to −5.6/−2.0/−3.8/−6.2/−5.5/−4.0/−3.3 per rad/s (≈ c0 − 1.8), robot1/gripper actions on training states change only by the ablation cost (0.02–0.05, zero sign flips), the edited policy brakes in the target overshoot phase (e.g. ep0 step 28: joint-0 action −1→−0.64 while v=−0.21), and in the linear closed-loop model the target+edit velocity decay and pulse displacement match the original training values within ~15%, while remaining stable for ζ from 0.4 to 0.6. Before saving, I refine the ζ estimate with a finer scan on the two cleanest joints (0, 4) over all target data and check it is consistent early and late in the episodes, to make sure the c=2 design point is right; then I save the edit, keep a copy in /work/best_1 and write the notes.

```python
def onestep_err_joint(d, r, K, zeta, joints, t0=0, T=500):
    jp = slice(19,26) if r==0 else slice(69,76); jv = slice(40,47) if r==0 else slice(90,97)
    a = d['actions'][:,t0:T-1, 0:7] if r==0 else d['actions'][:,t0:T-1,8:15]
    q=d['obs'][:,t0:T,jp]; v=d['obs'][:,t0:T,jv]; M=M_of(K,zeta)
    e0 = -0.05*a; v1p = M[1,0]*e0 + M[1,1]*v[:,:-1]
    return np.sqrt(np.mean((v1p-v[:,1:])**2,axis=(0,1)))[joints].mean()
zs = np.arange(0.3,1.21,0.05)
for name,d in [('train',tr),('target',tg)]:
    for (t0,T) in [(0,60),(60,200),(200,500)]:
        errs = [onestep_err_joint(d,0,50,z,[0,4],t0,T) for z in zs]
        print(f"{name} robot0 joints0,4 steps {t0}-{T}: best zeta {zs[np.argmin(errs)]:.2f}  (err {min(errs):.4f}; err at zeta=1 {errs[list(np.round(zs,2)).index(1.0)]:.4f})")
# also robot1 for reference
errs=[onestep_err_joint(tg,1,50,z,[0,4],0,500) for z in zs]; print("target robot1 best zeta", zs[np.argmin(errs)].round(2))
# K scan at zeta 0.5 for target robot0
for K in [40,45,50,55,60]:
    print("target robot0 K",K,"zeta0.5 err", round(onestep_err_joint(tg,0,K,0.5,[0,4]),4), " zeta0.6", round(onestep_err_joint(tg,0,K,0.6,[0,4]),4))
```