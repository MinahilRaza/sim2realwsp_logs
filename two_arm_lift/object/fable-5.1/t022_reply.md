HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing that only ends near/at the bar, so with the raised rim the fingertips reach rim level ~12 steps earlier than in training while the gripper is still over the pot wall, hook on it, and the arm wedges.

The pre-clip shoulder output is insensitive to any single input channel (|Δ| ≤ 0.04 per 0.2 std), so the swing is a distributed, essentially open-loop behaviour that I cannot retime through one perception channel; the candidate fixes are therefore (i) slowing the descent by un-saturating the shoulder output (output-side gain), or (ii) speeding the lateral servo (input-side gain on g2h-xy), and I need a closed-loop test to compare them. I will build a surrogate for the approach phase: the joint impedance dynamics as a critically damped unit-mass second-order system (kp=50, kd=2√50, target held for 50 ms — remembered robosuite behaviour), validated here by predicting next-step joint positions and velocities from the recorded (q, q̇, a); FK for eef positions is already validated. If the one-step prediction error is small (≪ the per-step motion), I can roll the policy forward kinematically (no contacts) and compare arcs for candidate edits against the rim geometry.

```python
from scipy.linalg import expm
wn = np.sqrt(50.0); kd = 2*wn; dt=0.05
# state [e, v] where e = q_des - q (q_des fixed within step): de/dt = -v, dv/dt = 50 e - kd v
Ac = np.array([[0,-1],[50,-kd]]); Phi = expm(Ac*dt)
def step_joint(q, v, a):
    e0 = 0.05*a; s = Phi@np.array([e0, v]); q_des = q+e0
    return q_des - s[0], s[1]
# validate on training data robot0 & robot1 (free motion phases t<25)
err_q=[]; err_v=[]; mv=[]
for e in range(0,100,5):
    for t in range(2,25):
        for r in (0,1):
            qs=F[f'robot{r}_joint_pos']; vs=F[f'robot{r}_joint_vel']; a=A_tr[e,t,(0 if r==0 else 8):(7 if r==0 else 15)]
            q=O_tr[e,t,qs]; v=O_tr[e,t,vs]; qn=O_tr[e,t+1,qs]; vn=O_tr[e,t+1,vs]
            qp,vp = step_joint(q,v,a)
            err_q.append(qp-qn); err_v.append(vp-vn); mv.append(qn-q)
err_q=np.array(err_q); err_v=np.array(err_v); mv=np.array(mv)
print('per-joint RMS one-step q error (rad):', np.round(np.sqrt((err_q**2).mean(0)),4), ' RMS actual per-step motion:', np.round(np.sqrt((mv**2).mean(0)),4))
print('per-joint RMS one-step v error (rad/s):', np.round(np.sqrt((err_v**2).mean(0)),3), ' RMS v:', np.round(np.sqrt((O_tr[:, :25, F['robot0_joint_vel']]**2).mean((0,1))),3))
print('mean signed q err', np.round(err_q.mean(0),4))
```