HYPOTHESIS: The target has a 2-step action delay and halved arm stiffness; the policy's fast-varying inputs (joint acceleration and velocity, which in training act as an immediate readout of its previous action) now carry delayed, rescaled information, which makes the gripper command noisier, so spurious early close flickers plus the slower descent start the grasp about 0.5-1 cm too high; the cube is gripped near its top and held low or slips.

With the fingers fully open, the mean gripper output vs height is only slightly shifted in the target (about +0.05-0.08 at -4 to -2.5 cm), but it is clearly noisier (sd 0.28-0.40 vs 0.24-0.26), and early positive flickers are much more frequent (9-22% of steps at -4 to -2.5 cm vs ≤6%). Combined with about 1.4× more steps per cm of descent, this explains the earlier onset. The likely noise source is the fast inputs: joint_acc had the largest gripper sensitivity (0.245). In the impedance model, joint_acc[t] = kp·(goal - q) - kd·q̇, so in training it reads out the previous action a[t-1], while in the target it reads a[t-3] at half stiffness. I'll test this physically: regress joint_acc[t] on the applied action (lag 0+1 in training, 2+1 in target) and on joint_vel, and compare coefficients against the model. I'll also measure how much of the gripper-output variance during the descent comes from each input group, by replacing that group with its local moving average (counterfactual smoothing). If joint_acc dominates the target's extra gripper noise, the input pathway from joint_acc is a key culprit.

```python
# 1) joint_acc model: acc[t] ~ alpha*a[t-1-delay] + beta*v[t]
for nm,d,delay in [('train',tr,0),('target',tg,2)]:
    o=d['obs'].astype(np.float64); a=d['actions'].astype(np.float64)
    t=np.arange(4,500)
    out=[]
    for j in range(7):
        X=np.c_[a[:,t-1-delay,j].ravel(), o[:,t,31+j].ravel(), np.ones(o.shape[0]*len(t))]
        Y=o[:,t,38+j].ravel()
        B,*_=np.linalg.lstsq(X,Y,rcond=None); r2=1-((Y-X@B)**2).sum()/((Y-Y.mean())**2).sum()
        out.append((j,B[0],B[1],r2))
    print(nm, pd.DataFrame(out,columns=['j','coef_a','coef_v','r2']).round(3).to_string(index=False))
# model prediction of acc at end of step for unit action from rest
for kp,kd,lab in [(50,2*np.sqrt(50),'train kp50'),(25,10,'target kp25')]:
    Phi=expm(np.array([[0,1],[-kp,-kd]])*0.05); e0=-0.05; eT,vT=Phi@np.array([e0,0.0]); acc=-kp*eT-kd*vT
    print(lab,'end-of-step: dq',round(eT+0.05,5),'v',round(vT,4),'acc',round(acc,3),' acc/a coefficient approx (for v=0)')
```