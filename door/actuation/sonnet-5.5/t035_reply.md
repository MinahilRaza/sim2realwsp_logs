HYPOTHESIS: the target arm responds with a different effective gain in each joint (not a uniform ~0.5x), so the policy's coordinated joint-space sweep drifts into a different posture (q0 up ~0.08, q2 down ~0.065 at the same handle angle, with the fingertip geometry nearly unchanged), and the policy's posture-dependent commands then lead it to the stall.

At handle = 0.7 rad, the target arm's configuration relative to training, for the same door rotation, is shifted by q0 +0.08, q1 +0.035, q2 -0.065, which is close to the stalled-versus-successful difference inside the target (+0.06, +0.06, -0.04), while the handle-to-eef geometry is almost unchanged. So the target moves the arm along a posture direction (a null-space drift) that the policy does not regulate. A non-uniform per-joint response would cause exactly that. I can measure each joint's gain cleanly: at step 0 the commanded actions are identical in both environments and the arm starts at rest, so the first nonzero displacement (step 3 in the target, step 1 in training) gives the per-joint response ratio directly.

```python
np.set_printoptions(linewidth=220, suppress=True, precision=4)
a0 = A_tr[:,0,:7]; assert np.abs(a0-A_tg[:,0,:7]).max()==0
dq1_tr = q_tr[:,1]-q_tr[:,0]         # response to a_0 (train, immediate)
dq3_tg = q_tg[:,3]-q_tg[:,2]         # target: first moving step (delay 2)
print('mean |dq1_tr|',np.abs(dq1_tr).mean(0).round(5)); print('mean |dq3_tg|',np.abs(dq3_tg).mean(0).round(5))
print('v at t=2 target (should be ~0):',np.abs(O_tg[:,2,35:42]).mean(0).round(5))
# per joint ratio via regression through origin on a0
def ratio(dq,a): return (dq*a).sum(0)/(a*a).sum(0)
r1=ratio(dq1_tr,a0*0.05); r3=ratio(dq3_tg,a0*0.05)
print('train first-step response per unit delta  (theory kp50: %.4f)'%(-(np.exp(-np.sqrt(50)*.05)*(1+np.sqrt(50)*.05)-1)),r1.round(4))
print('target first-step response per unit delta (theory kp25: %.4f)'%(-(np.exp(-5*.05)*(1+5*.05)-1)),r3.round(4))
print('ratio target/train per joint:',(r3/r1).round(3))
# second moving step: train t=1->2 , target t=3->4, with actions a_0,a_1 : use model-free ratio of velocity after first step
v2_tr=O_tr[:,2,35:42]; v4_tg=O_tg[:,4,35:42]
print('velocity after 2 moving steps / a0 : train',ratio(v2_tr,a0).round(4),' target',ratio(v4_tg,a0).round(4))
print('a0 mean',a0.mean(0).round(2), ' n eps',a0.shape[0])
# per-joint kp implied from first-step ratio  (invert B(kp) for ratio of B)
from scipy.optimize import brentq
def Bf(kp): w=np.sqrt(kp); return -(np.exp(-w*.05)*(1+w*.05)-1)
for j in range(7):
    target_B = Bf(50)*(r3[j]/r1[j]) if abs(r1[j])>1e-9 else np.nan
    try: kpj=brentq(lambda k:Bf(k)-target_B,1,200)
    except Exception: kpj=np.nan
    print('joint',j,'implied kp',round(kpj,1))
```