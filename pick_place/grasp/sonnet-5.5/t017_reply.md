HYPOTHESIS: The target gripper's fingers move ~2.5-3x slower (speed capped at ~0.02 m/s per finger), which breaks the policy's fast-finger timing at grasp (lifts before the fingers reach the carton) and at release (carton freed ~10 steps late, carried past the compartment).

Two results change the picture.
- Arm pre-clip outputs are often saturated (34% of approach values above 2.5), so scaling arm outputs would slow the arm unevenly. A global "slow the arm" fix is less clean than it looked.
- The gripper command flips sign on 70% of steps in training (48% in the target). The policy drives the gripper like a pulse-width signal, and how the fingers respond to that depends on the gripper's control law.

Before designing any gripper-related edit I need that law. Two candidates:
- Direct position target: the finger target follows a7 each step, so the fingers chase the mean command.
- Integrator: the target ramps with sign(a7), so only the duty cycle matters.
For each, I'll check the "rate-limited" variant the target shows. I'll fit, on free-finger steps (carton far from the hand, no contact), the next-step gap change as a function of the current gap and the current and previous commands, in both environments. A direct-position law shows a strong dependence on (target(a7) − gap). An integrator law shows a dependence on the summed past signs instead.

```python
def free_mask(o, P):
    d=np.linalg.norm(o[:,:,49:52]-o[:,:,7:10],axis=-1)
    return (d>0.10)&(~P[:,:,1])
for nm,(o,a,P) in {'train':(tr['obs'],tr['actions'],tr['phases']), 'target':(obs_t,act_t,tg['phases'])}.items():
    gap=o[:,:,60]-o[:,:,61]; fm=free_mask(o,P)
    T=slice(3,499)
    dg = (gap[:,4:500]-gap[:,3:499])
    tgt_now = 0.04*(1-a[:,3:499,7])   # direct-position hypothesis target gap (a=-1 -> 0.08, +1 -> 0)
    s1=np.sign(a[:,3:499,7]); s2=np.sign(a[:,2:498,7]); s3=np.sign(a[:,1:497,7])
    m=fm[:,3:499]&(gap[:,3:499]>0.005)&(gap[:,3:499]<0.078)
    X=np.stack([tgt_now-gap[:,3:499], s1, s2, s3, a[:,3:499,7], o[:,3:499,62]-o[:,3:499,63]],-1)[m]; y=dg[m]
    for cols,lab in [([0],'pos-err'),([1,2,3],'signs t,t-1,t-2'),([0,1,2,3],'both'),([0,1,2,3,4,5],'all+vel')]:
        r=LinearRegression().fit(X[:,cols],y); print(nm, lab, 'R2', round(r.score(X[:,cols],y),3), 'coef', r.coef_.round(4))
# show a train free-finger sequence step by step
k=3; t0=20
print([ (t, round(float(tr['actions'][k,t,7]),2), round(float(tr['obs'][k,t,60]-tr['obs'][k,t,61]),4)) for t in range(t0,t0+25)])
```