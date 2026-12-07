HYPOTHESIS: the policy uses its free finger (finger 2 = its own gripper target, read back through obs 61) as a phase memory ("open" = turn/push, "closing" = grasp/pull); in the target the spring-loaded lever's lag shifts the hand slightly ahead of the lever tip and the policy's gripper set-point toward closed, so this memory drifts into "pull" while the handle is only ~1 rad turned, the push collapses and the handle springs back.

The finger regression settles the geometry: the hand's y-axis (finger opening axis) is roughly world −y, finger 1 is the back finger that is blocked behind the lever in training (f1 tracks the hand offset with R² 0.93: it is in contact), and finger 2 is the free finger that simply shows the gripper's commanded target (−0.02/−0.03 during the turn, −0.005 in the pull); in the target both fingers are free and symmetric, so finger 1 never hooks and the drifting gripper target closes them. Since cutting the finger pathway at W0 disturbs the approach phase, I will check how concentrated the finger-2 → push mediation is inside the network: for target turn states I set obs 61 to the training set-point and attribute the resulting change of a[3]/a[5]/a[1] to individual first-layer units (changing one h0 unit at a time), to see whether a few units carry the "phase" signal.

```python
def forward_from_h0(Wd,h0):
    pre1=h0@Wd['W1'].T+Wd['b1']; h1=np.tanh(pre1); return np.clip(h1@Wd['W2'].T+Wd['b2'],-1,1), h1
X=Xg[::3]; Xo=X.copy(); Xo[:,61]=-0.030
x0,pre0,h0,pre1,h1,out0=policy_forward(W,X); x1,_,h0o,_,h1o,out1=policy_forward(W,Xo)
print("a[3] base %.3f -> with f2=-0.03: %.3f ; a[5] %.3f -> %.3f ; a[7] %.3f -> %.3f"%(out0[:,3].mean(),out1[:,3].mean(),out0[:,5].mean(),out1[:,5].mean(),out0[:,7].mean(),out1[:,7].mean()))
dh0=np.abs(h0o-h0).mean(0); top=np.argsort(-dh0)[:12]
print("h0 units most changed by f2 swap:", [(int(j), round(dh0[j],3), round(W0[j,61],3)) for j in top])
# single-unit attribution
contrib=np.zeros((256,8))
for j in range(256):
    h=h0.copy(); h[:,j]=h0o[:,j]; o,_=forward_from_h0(W,h); contrib[j]=(o-out0).mean(0)
for k in [3,5,1,7]:
    order=np.argsort(-np.abs(contrib[:,k]))[:8]
    print(f"a[{k}] total change {out1[:,k].mean()-out0[:,k].mean():+.3f}; sum of single-unit effects {contrib[:,k].sum():+.3f}; top units:", [(int(j), round(contrib[j,k],3)) for j in order])
```