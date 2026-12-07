HYPOTHESIS: The target delays all actions (arm and gripper) by exactly 2 control steps and uses a softer arm controller (kp ≈ 37.5 instead of 50), so the policy's high-gain feedback oscillates at the grasp and loses the cube.

Run 3 shows R² peaking sharply at d=0 in training (0.9975) and at d=2 in target (0.9979), so the latency is confirmed. The gain and decay per step go from (0.087, 0.445) to (0.068, 0.495). A critically damped impedance with ωn = sqrt(kp) predicts gain 0.05·kp·0.05·exp(-0.05·ωn) and decay (1-0.05·ωn)·exp(-0.05·ωn). These come out at (0.0878, 0.454) for kp=50 and (0.0690, 0.511) for kp=37.5, so a kp reduction of about 25% fits both numbers. The gripper command now also flips back and forth. Next I look at whether contact, friction or mass differ too (cube slip in hand, residuals of the dynamics while holding), and at what the failed episodes look like phase by phase. If the holding residuals are small and slip is only present when the command opens, latency plus softness is the complete cause.

```python
import matplotlib; matplotlib.use('Agg')
def fw(X): return X[...,56]-X[...,57]
for i in [0,1,2,12,13,18,10,14,15,17,16,4]:
    s=ta['seed'][i]; print('\n=== seed',s,'succ',ta['success'][i])
    for nm,Ob,Ac in [('ta',P,B),('tr',O,A)]:
        t=np.arange(60,500,20)
        print(nm,'cube z ',np.round(Ob[i,t,2]-0.8,3))
        print(nm,'d      ',np.round(np.linalg.norm(Ob[i,t,7:10],axis=1),3))
        print(nm,'fw     ',np.round(fw(Ob[i,t]),3))
    print('ta grip cmd t110-150',np.round(B[i,110:150,7],1))
    print('tr grip cmd t 90-130',np.round(A[i,90:130,7],1))
    print('ta grip cmd last30',np.round(B[i,470:500,7],1)); print('ta cube z last',np.round(P[i,470:500:3,2]-.8,3))
```