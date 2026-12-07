HYPOTHESIS: the target cube is larger, which shifts the finger-width input by about 8 mm at grasp and the cube z input by about 3.5 mm at rest. The shifted width reading pushes the policy's arm actions and lowers the height where the arm settles, so the cube is held only just above the 0.84 m threshold.

The counterfactual shows that a width shift of -8 mm changes the arm actions by 0.08-0.13 per joint. The same shift in cube z, or in gripper-to-cube z, barely changes any action, so finger width is the input with the strongest influence. I still need to see what the policy does in the hold phase, since a mean arm action far from zero while the arm stays put is odd. Next I'll look at the time series for a clean target episode, and then build a Panda forward-kinematics model, checked against eef_pos, so I can turn joint-action changes into end-effector motion.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
e=4
print('target ep4 hold phase: t, eef z, cube z, a_arm, jvel')
for t in range(150,162):
    print(t, '%.4f %.4f'%(o_tg[e,t,47], o_tg[e,t,2]), a_tg[e,t,:7], o_tg[e,t,31:38])
# autocorrelation of arm actions in the hold phase
m = s_tr[:, :]; 
def lag1(a, s):
    x=[];y=[]
    for ep in range(len(a)):
        idx = np.where(s[ep])[0]; idx = idx[idx>150]
        idx = idx[idx<499]
        x.append(a[ep,idx,:7]); y.append(a[ep,idx+1,:7])
    x=np.concatenate(x); y=np.concatenate(y)
    return np.array([np.corrcoef(x[:,j],y[:,j])[0,1] for j in range(7)])
print('lag-1 autocorr train', lag1(a_tr,s_tr)); print('lag-1 autocorr target', lag1(a_tg,s_tg))

# Panda FK (modified DH), remembered parameters -> check against eef_pos
def fk(q, tcp=0.1034+0.107):
    a_=[0,0,0,0.0825,-0.0825,0,0.088,0]; d_=[0.333,0,0.316,0,0.384,0,0,tcp]; al=[0,-np.pi/2,np.pi/2,np.pi/2,-np.pi/2,np.pi/2,np.pi/2,0]
    T=np.eye(4)
    qq=list(q)+[0]
    for i in range(8):
        ca,sa=np.cos(al[i]),np.sin(al[i]); ct,st=np.cos(qq[i]),np.sin(qq[i])
        A=np.array([[ct,-st,0,a_[i]],[st*ca,ct*ca,-sa,-sa*d_[i]],[st*sa,ct*sa,ca,ca*d_[i]],[0,0,0,1]])
        T=T@A
    return T[:3,3]
idx = [(e,t) for e in range(5) for t in (0,50,100,200,300)]
P = np.array([fk(o_tr[e,t,10:17]) for e,t in idx]); E = np.array([o_tr[e,t,45:48] for e,t in idx])
print('eef - fk mean', (E-P).mean(0), 'std', (E-P).std(0))
```