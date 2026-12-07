HYPOTHESIS: In the target environment every action (arm and gripper) takes effect 3 control steps (150 ms) late, and the joint impedance controller is softer (kp about 37.5 instead of 50, still critically damped); the memoryless policy acts on stale state, so its feedback loop overshoots, oscillates, and grasps badly.

The lag fit is decisive: the best R² is at lag 0 in train (0.999) and lag 3 in target (0.999–1.000) for all 7 joints, and motion is exactly zero until t=3. The first-response slope ratio is 0.785 on every joint. A critically damped controller gives v gain = 0.05·ω²·dt·e^(−ω·dt) and decay = (1−ω·dt)·e^(−ω·dt). At kp=50 this predicts 0.0878 / 0.454 (train measured 0.088 / 0.44–0.45), and at kp=37.5 it predicts 0.069 / 0.51 (target measured 0.069 / 0.50). So the physical story is delay plus 0.75× stiffness, with inertia and damping ratio unchanged. Next I will look at how this becomes failure in the closed loop: phase timelines (distance, gripper, height), action oscillation (sign flips and spectrum), and velocity oscillation for target versus train. I will also check for further contact-phase differences such as slip in the grasp. If the delay is the cause, the target should show oscillatory actions and velocities with a period of roughly 4×delay or more, growing near the cube.

```python
def timeline(O,A,R,e,ts):
    o=O[e]; g=np.linalg.norm(o[:,F['gripper_to_cube_pos']],axis=1)
    for t in ts:
        print('t%3d d=%.3f dz=%.3f eefz=%.3f cubez=%.3f fw=%.4f a7=%+.2f |v|=%.2f a=%s'%(t,g[t],o[t,9],o[t,47],o[t,2],o[t,56]-o[t,57],A[e,t,7],np.linalg.norm(o[t,F['joint_vel']]),A[e,t,:7].round(2)))
for sd in [1,14]:
    k=list(idx).index(sd)
    print('seed',sd,'TRAIN'); timeline(OTa,ATa,None,sd,list(range(0,60,6))+list(range(60,150,10)))
    print('seed',sd,'TARGET succ',tg['success'][k]); timeline(OGa,AGa,None,k,list(range(0,60,6))+list(range(60,300,15)))
# oscillation statistics: rms of action change per step, sign-flip rate of joint velocity, spectrum peak
def osc(O,A,T0,T1):
    da=np.diff(A[:,T0:T1,:7],axis=1); v=O[:,T0:T1,F['joint_vel']]
    flips=(np.sign(v[:,1:])!=np.sign(v[:,:-1])).mean((0,1))
    return np.sqrt((da**2).mean((0,1))), flips, np.sqrt((v**2).mean((0,1)))
for T0,T1 in [(5,60),(60,200),(200,480)]:
    for nm,O,A in [('train-matched',OTa[idx],ATa[idx]),('target',OGa,AGa)]:
        r=osc(O,A,T0,T1); print(T0,T1,nm,'rms da',r[0].round(3),'flip',r[1].round(2),'rms v',r[2].round(2))
```