HYPOTHESIS: Robot0's gripper is force-limited in the target environment, so its fingers close about 2x slower (about 16 instead of 8 steps). The policy starts lifting on its trained schedule while robot0's fingers are still only half closed, so robot0's gripper slides up off its handle (or clamps it off-centre and later slips).

Seed 65 shows the mechanism clearly. Both grippers are commanded closed at steps 41-46 in both environments:
- In training, robot0's gap goes 0.078 → 0.022 by step 51 and the lift starts at about step 52 with a firm grasp.
- In the target, robot0's gap is still 0.049 at step 51 and 0.028 at step 56. The arms lift anyway (robot0's grip site rises 0.920 → 0.958), the handle slides out (offset -0.01 → -0.066 m), and the fingers close on nothing (gap 0.003). The policy then reopens and retries.

So the failure is a timing mismatch: the lift is not gated strongly enough on robot0's fingers having closed. To localize it in the network, I first need a "lift intent" readout from actions. I will regress each grip site's next-step displacement on its arm actions in the grasp/lift window of the training data; this is a model of the environment, not of the weights. Then I can measure how the policy's commanded lift depends on robot0's finger inputs (positions 65-66, velocities 67-68). I will also look at the normalisation constants of those inputs.

```python
from numpy.linalg import lstsq
def fit_eef_map(d, eps, r):
    aj = slice(0,7) if r==0 else slice(8,15)
    ei = slice(54,57) if r==0 else slice(104,107)
    X=[];Y=[]
    for e in eps:
        O=d['obs'][e]; A=d['actions'][e]
        for t in range(30,120):
            X.append(A[t,aj]); Y.append(O[t+1,ei]-O[t,ei])
    X=np.array(X);Y=np.array(Y)
    B,_,_,_=lstsq(np.c_[X,np.ones(len(X))],Y,rcond=None)
    pred=np.c_[X,np.ones(len(X))]@B
    r2=1-((Y-pred)**2).sum(0)/((Y-Y.mean(0))**2).sum(0)
    return B, r2
B0,r20=fit_eef_map(tr,range(100),0); B1,r21=fit_eef_map(tr,range(100),1)
print('R2 robot0',r20.round(3),'robot1',r21.round(3))
print('z-coefs robot0', B0[:7,2].round(4), 'robot1', B1[:7,2].round(4))
m=NORM['obs_mean']; v=NORM['obs_var']; print(NORM.keys())
for k in ['robot0_gripper_qpos','robot0_gripper_qvel','robot1_gripper_qpos','robot1_gripper_qvel','gripper0_to_handle0']:
    sl=OBS_FIELDS[k]; print(k,'mean',m[sl].round(4),'std',np.sqrt(v[sl]).round(4))
```