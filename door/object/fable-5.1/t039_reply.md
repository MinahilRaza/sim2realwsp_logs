HYPOTHESIS: the policy uses its free finger (finger 2 = its own gripper target read back through obs 61) as a phase memory; in the target the lagging spring-loaded lever shifts the hand slightly ahead of the lever tip and the gripper set-point toward closed, so this memory drifts into "pull" while the handle is only ~1 rad turned, the push collapses and the handle springs back.

The network has its own turn-phase detectors: h1 units 186 and 92 are ≈ +0.8 while turning (in both environments), −0.9/−0.5 during the approach and −0.8/−0.66 during the pull, and unit 186 currently even pushes the gripper toward closing (W2[7,186] = +0.055). Such a unit is a natural place to make the gripper command phase-aware: a negative W2[7,186] biases the gripper open only while turning and toward closing in the approach and pull. Before using it I must check that these units are robust: how they are distributed over target turn states (including the late, deteriorating ones) and what inputs drive them, in particular that they do not depend on the finger state (otherwise the gate would collapse exactly when the fingers start closing).

```python
for j in [186,92,251,79]:
    h_tg=H['tg_turn'][:,j]; h_tr=H['tr_turn'][:,j]
    print(f"unit {j}: frac>0.5 tr_turn {np.mean(h_tr>0.5):.2f}, tg_turn {np.mean(h_tg>0.5):.2f}; percentiles tg_turn", np.percentile(h_tg,[5,25,50,75,95]).round(2))
# time course of unit 186 and 92 in target ep3 and train ep3
_,_,_,_,h1_tg3,_=policy_forward(W,o_tg[3]); _,_,_,_,h1_tr3,_=policy_forward(W,o_tr[3])
print("unit186 target ep3 @ steps 0,20,40,50,60,80,100,120,140,160,180,200,250,300:", [f"{h1_tg3[t,186]:+.2f}" for t in [0,20,40,50,60,80,100,120,140,160,180,200,250,300]])
print("unit186 train  ep3:", [f"{h1_tr3[t,186]:+.2f}" for t in [0,20,40,50,60,80,100,120,140,160,180,200,250,300]])
print("unit92  target ep3:", [f"{h1_tg3[t,92]:+.2f}" for t in [0,20,40,50,60,80,100,120,140,160,180,200,250,300]])
print("unit92  train  ep3:", [f"{h1_tr3[t,92]:+.2f}" for t in [0,20,40,50,60,80,100,120,140,160,180,200,250,300]])
# input sensitivities of units on target turn states
def unit_sens(j, X):
    base=hidden(W,X)[1][:,j].mean(); out={}
    for nm,idx,dl in [('f2 closed(+1cm)',61,0.01),('f1 closed(-1cm)',60,-0.01),('hq +0.3',13,0.3),('hinge +0.1',6,0.1),('hinge +0.3',6,0.3),('h2e z -0.01',12,-0.01),('h2e y -0.01',11,-0.01),('h2e x -0.01',10,-0.01)]:
        X2=X.copy(); X2[:,idx]+=dl; out[nm]=round(hidden(W,X2)[1][:,j].mean()-base,3)
    X2=X.copy(); X2[:,60]=0.005; X2[:,61]=-0.005; out['fingers fully closed']=round(hidden(W,X2)[1][:,j].mean()-base,3)
    X2=X.copy(); X2[:,60]=0.038; X2[:,61]=-0.035; out['fingers fully open']=round(hidden(W,X2)[1][:,j].mean()-base,3)
    X2=X.copy(); X2[:,10:13]*=3; out['dist x3']=round(hidden(W,X2)[1][:,j].mean()-base,3)
    return base.round(2), out
for j in [186,92]:
    print(f"unit {j} sensitivities on target turn states:", unit_sens(j,Xg))
```