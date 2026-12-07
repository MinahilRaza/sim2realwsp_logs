HYPOTHESIS: The 2-step action latency and the softer servo (kp 50→25, kd 14→10) make the policy's joint-velocity/acceleration feedback too strong for the target: fast modes lightly damped, slow posture modes ~20% slower. The arm drifts along its redundant directions and the policy stalls at the latch. Reading joint velocity/acceleration at about half strength restores the training closed-loop dynamics.

The α scan shows α≈0.5–0.6 reproduces the training model on every summary I have: turn fast 0.79–0.81 vs 0.79, posture time constants 65–68/47–49/17 vs 65/46/17, reach 98–101/62–65/30–32 vs 96/64/35. A steady-state argument agrees: with v_ss = g·a_ff/(1+g·α·Kv), α=0.5 makes the target's joint speed per unit intent equal to training's (0.090 vs 0.089·a_ff for Kv≈5). F1 has one side effect: the gripper output also reads the velocity inputs. On training states its turn-phase mean rises from 0.04 to 0.43 (sign agreement 71%), so the gripper would close earlier during the turn. The gripper is not affected by the servo change, so ideally its reading of joint motion should stay unchanged. I'll check whether the gripper's velocity dependence comes from specific joints that matter little for arm stability, by comparing per-joint gripper sensitivities with each joint's role in the fast/slow modes. If so, restricting the scaling to the arm-critical joints would keep the dynamics fix while sparing the gripper.

```python
Xturn=Xs; Xreach=Xr
def out_sens(W,X,cols,eps_raw):
    base=policy_forward(W,X)[5]; r=[]
    for c_,e_ in zip(cols,eps_raw):
        Xp=X.copy(); Xp[:,c_]+=e_; r.append(((policy_forward(W,Xp)[5]-base)/e_*e_/0.05*0.05))
    return np.array(r)  # (ncols, N, 8)
# sensitivity per one-std change of each joint vel/acc input
sv=out_sens(Worig,Xturn,list(vel),list(s[vel])); sa=out_sens(Worig,Xturn,list(acc),list(s[acc]))
print('turn: |d a7| per 1 std of v_j',np.abs(sv[:,:,7]).mean(1).round(3),' signed',sv[:,:,7].mean(1).round(3))
print('turn: |d a7| per 1 std of acc_j',np.abs(sa[:,:,7]).mean(1).round(3),' signed',sa[:,:,7].mean(1).round(3))
print('turn: |d a_arm| per 1 std v_j (sum over arm outputs)',np.abs(sv[:,:,:7]).mean(1).sum(1).round(3))
# typical velocity magnitudes per joint in train turn phase (in std units)
print('train turn |v_j|/std',(np.abs(Otr[:,:-2][pm['turn']][:,vel])/s[vel]).mean(0).round(2))
# model: alpha only on subset of joints
for subset in [[0,1,2,3,4,5,6],[3,4,5,6],[0,3,4,5,6],[0,2,3,4,5,6]]:
    avv=np.ones(7); avv[subset]=0.5
    def eigs_sub(Kq_,Kv_,Ka_):
        Ka_s=Ka_*avv[None,None,:]
        return closed_loop_eigs3(Kq_,Kv_,Ka_s,25,10,2,[1]*7,avvec=avv)
    e1=eigs_sub(Kq,Kv,Ka); e2=eigs_sub(Kq_r,Kv_r,Ka_r)
    print('alpha .5 on joints',subset,'turn',summarize2(e1)['fast_med'],summarize2(e1)['fast_p90'],slow_tc(e1),' reach',summarize2(e2)['fast_med'],slow_tc(e2))
```