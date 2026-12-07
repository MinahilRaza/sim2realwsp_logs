HYPOTHESIS: The 2-step action latency and the softer servo (kp 50→25, kd 14→10) make the policy's joint-velocity feedback too strong for the target arm, especially on the wrist/elbow joints (3–6) that carry the fast mode. That causes oscillation, slower posture correction, null-space drift, and the stall at the latch. Reducing how strongly the network reads those joints' motion restores the training dynamics. The gripper's reading of base-joint motion should stay unchanged.

Before the latch (handle 0.5–0.9) the gripper command state is about −0.1 (half-open) in target successes, target failures and training alike (p=0.51), and the finger width is ~0.058 m in all. So gripper behaviour is not what separates success from failure; closing comes after the latch releases. F1's fully closed gripper during the turn would therefore leave the trained regime. The policy also reads gripper_qpos strongly (e.g. for a3), which would feed back into arm actions in an untested way. So I'll look for a velocity-reading edit that keeps the arm-dynamics benefit and limits the gripper shift. The gripper reads mostly v0 and acc0–2, while the fast mode lives in joints 3–6. I'll compare variants that scale only some joints' velocity/acc inputs, measuring arm dynamics in the model and the gripper shift and predicted closure profile on training states.

```python
def variant(vel_j, acc_j, alpha=0.5):
    cols=np.r_[vel[vel_j], acc[acc_j]] if len(acc_j) else vel[vel_j]
    return make_input_scale(Worig, cols, alpha)
def model_eval(vel_j, acc_j, alpha=0.5):
    avv=np.ones(7); avv[vel_j]=alpha; aav=np.ones(7); aav[acc_j]=alpha
    e1=closed_loop_eigs3(Kq,Kv,Ka*aav[None,None,:],25,10,2,[1]*7,avvec=avv)
    e2=closed_loop_eigs3(Kq_r,Kv_r,Ka_r*aav[None,None,:],25,10,2,[1]*7,avvec=avv)
    s1=summarize2(e1); s2=summarize2(e2)
    return f"turn {s1['fast_med']}/{s1['fast_p90']} slow {slow_tc(e1)[:3]} | reach {s2['fast_med']} slow {slow_tc(e2)[:3]}"
variants={'V1 vel+acc all':(list(range(7)),list(range(7))),'V2 vel j3-6':([3,4,5,6],[]),'V3 vel+acc j3-6':([3,4,5,6],[3,4,5,6]),
          'V4 vel j2-6':([2,3,4,5,6],[]),'V5 vel j1-6, acc j3-6':([1,2,3,4,5,6],[3,4,5,6]),'V6 vel j2-6, acc j3-6':([2,3,4,5,6],[3,4,5,6]),'V7 vel all':(list(range(7)),[])}
print('orig target :',model_eval([],[],1.0))
for nm,(vj,aj) in variants.items():
    W_=variant(vj,aj)
    g=grip_check(Worig,W_,tr,okeps); prof=integ_profile(W_,tr,okeps[:60])
    print(f'{nm:24s}',model_eval(vj,aj),f'| grip turn mean {g["turn"][2]} agr {g["turn"][0]} pull mean {g["pull"][2]} | width hq.5-.9 {prof["hq.5-.9"]} hq.9+ {prof["hq.9+"]}')
print('orig grip: turn mean 0.04, pull 0.058; width hq.5-.9 0.0441, hq.9+ 0.0271')
```