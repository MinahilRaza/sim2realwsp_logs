HYPOTHESIS: Two actuation differences: (1) the base velocity command is clipped to ±0.15 (training passes up to about 0.33) and has more latency; (2) the shoulder pitch sh1 on the robot reaches only about 0.28 rad (median when commanded to its maximum) vs about 0.40 in training. The second is either a downstream effect of the clipped velocity on the arm-control network or a separate robot-side limit.

When sh1 is commanded to its maximum, training sh1 sits at 0.36-0.43 rad (10th-90th percentile) and target sh1 at 0.25-0.30. The arm-control network's output means also differ, most strongly in indices 1 and 2 (-0.38 → -0.02 and 0.45 → 0.02), which could be velocity-related outputs responding to the clipped commands. Next I'll map the arm-control outputs to the wrapper signals in the target by linear regression (vel_target, pose_target, arm_ref vs the 12 raw outputs). That tells me which output index is sh1. Then I'll compare that index between environments, conditioned on similar commanded sh1. If the sh1 output index itself differs, the arm-control network sees different inputs and produces a lower shoulder. If the index matches but arm_ref differs, the robot-side mapping or limit changed. Either way this is a model of the data, not a weight fit.

```python
c=C[5]
lo5=cols(c,'low.policy.s.out.action',12)
X=np.c_[lo5, np.ones(len(lo5))]
targets={'vt':cols(c,'wrapper_out.vel_target',3),'pt':cols(c,'wrapper_out.pose_target',3),'ref':cols(c,'wrapper_out.arm_ref',7)[:,:6]}
for nm,Y in targets.items():
    for j in range(Y.shape[1]):
        coef,res_,_,_=np.linalg.lstsq(X,Y[:,j],rcond=None)
        r2=1-np.var(Y[:,j]-X@coef)/np.var(Y[:,j])
        top=np.argsort(-np.abs(coef[:12]))[:2]
        print(nm,j,'r2=%.3f'%r2,'top idx',top,np.round(coef[top],3),'b=%.3f'%coef[12])
```