HYPOTHESIS: the policy's fast feedback on joint velocity and acceleration, which damps motion in the training environment, becomes unstable (limit-cycle oscillation) once the commands are delayed by 2 steps. That is visible as saturated ±1 bang-bang oscillations in joint 2's action from step ~84 on. They disturb the arm and corrupt the velocity inputs the network uses for gripper timing (a7), which closes the gripper too early and lets the arm wobble during the grasp and lift.

Joint 2's action oscillates mildly in training (±0.4–0.6) and violently in the target (saturated ±1, joint-2 velocity ±0.06–0.09 rad/s). Next I'll quantify this across all joints and episodes. For steps 150–500 I'll compute per-joint action standard deviation, mean absolute step-to-step action change and joint velocity amplitude in train vs target, and the dominant oscillation period.

```python
def osc_stats(O,A,E,t0=150):
    sd_a=A[:E,t0:,:8].std(1).mean(0)                   # temporal std of each action dim, averaged over eps
    flips=np.abs(np.diff(A[:E,t0:,:8],axis=1)).mean((0,1))
    vstd=O[:E,t0:,31:38].std(1).mean(0)
    return sd_a,flips,vstd
for nm,O,A,E in (("train(100)",O_tr,A_tr,100),("train(0-19)",O_tr,A_tr,20),("target(20)",O_tg,A_tg,20)):
    s,f,v=osc_stats(O,A,E); print(nm); print("  action temporal std ",s.round(2)); print("  mean |da| step-step ",f.round(2)); print("  joint vel std       ",v.round(3))
# dominant period of action j in hold phase (steps 200-500), averaged power spectra over eps
def spec(A,E,j,t0=200):
    x=A[:E,t0:,j]; x=x-x.mean(1,keepdims=True); P=(np.abs(np.fft.rfft(x,axis=1))**2).mean(0); f=np.fft.rfftfreq(x.shape[1]); return f,P
for j in range(7):
    out=[]
    for nm,A,E in (("tr",A_tr,100),("tg",A_tg,20)):
        f,P=spec(A,E,j); k=np.argmax(P[1:])+1; out.append((nm,round(1/f[k],1),round(P[k]/P.sum(),2)))
    print("joint",j,"dominant period (steps) & power fraction:",out)
# oscillation onset in target: first time |a2 change| large. when does joint 2 start oscillating, relative to dist?
for e in (2,3,11,5,6):
    dd=np.abs(np.diff(A_tg[e,:,2])); t=np.where(dd>0.8)[0]; print("ep",e,"first big a2 jump (target) at t",t[:3], "dist then",np.linalg.norm(O_tg[e,t[0],7:10]).round(3) if len(t) else None)
```