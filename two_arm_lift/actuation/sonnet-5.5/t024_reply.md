HYPOTHESIS: Robot0's joint controller is underdamped in the target (kp = 50, ζ ≈ 0.5). The excess reach speed comes mainly from joint 1 (shoulder pitch). Its command is about 3× beyond the clip during the reach (mean |z| 3.0) but small when holding (mean |z| 0.28, 90th percentile 0.69). Its speed limit, and with it the damping, is therefore lost entirely to clipping.

The phase table separates the joints. Joint 1 is the only robot0 joint heavily saturated during the reach and nearly idle in the hold. Joints 2 and 3 saturate in the hold (mean z 0.6–0.84), where they carry the pot, but are moderate during the reach (mean |z| 0.67 and 0.32). Joints 5 and 6 are moderately saturated during the reach (mean |z| 1.35 and 1.49). So a correction that compresses joint 1's command would not take holding effort away from the joints that need it. To check that joint 1 is where the realizable damping falls short, I'll run counterfactual policy wrappers in the reach model. One applies the idealised compensation (damping after clipping) only to joint 1 and the realizable one to the other joints. A second does the reverse. If "ideal on joint 1 only" recovers most of the full ideal's improvement, the fix can concentrate on joint 1's saturation.

```python
def mixed(o, ideal_joints, s=0.851, c=-1.93):
    z=zfun(W0,o); a=np.clip(z,-1,1)
    for j in range(7):
        if j in ideal_joints: a[:,j]=np.clip(s*np.clip(z[:,j],-1,1)+c*o[:,40+j],-1,1)
        else: a[:,j]=np.clip(s*z[:,j]+c*o[:,40+j],-1,1)
    return a
for nm,ij in [('ideal j1 only',[1]),('ideal j1,5,6',[1,5,6]),('ideal all but j1',[0,2,3,4,5,6]),('ideal all',list(range(7)))]:
    SO,SA=sim_batch_f(lambda o: mixed(o,ij),O0_all,(0.525,1.05),NS); metrics2(SO,nm)
```