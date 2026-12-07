HYPOTHESIS: The 2-step action latency and the softer servo (kp 50→25, kd 14→10) make the policy's joint-velocity feedback too strong for the target arm: oscillation, slower posture correction, null-space drift, then a stall at the latch. Reducing how strongly it reads joint motion restores the training dynamics. The open question is whether the induced gripper shift is harmful.

Every velocity-reading variant shifts the turn-phase gripper command slightly toward closing (mean +0.13 to +0.43 vs +0.04). In my open-loop integrator proxy even +0.1 integrates to a closed command. That proxy ignores feedback, though: the policy reads gripper_qpos. If it has negative feedback from finger opening to the gripper command, a small bias shift only moves the equilibrium width a little, so the proxy overstates the effect. If the fingers do close further, they would clamp the lever, as already happens in the pull phase (observed width ~0.040 m there vs ~0.059 m during the turn). What matters then is how much the arm actions depend on that finger state. I'll measure (1) the gripper's self-feedback ∂a7/∂(finger opening) on turn states, giving the equilibrium-width shift per unit command bias, and (2) how the original arm actions change on training turn states if the fingers are set to the clamped width (0.040) instead of the recorded one.

```python
gq=OBS_FIELDS['gripper_qpos']  # 60,61 : finger joints (q0 ~ +w/2, q1 ~ -w/2)
def set_width(X,w):
    X=X.copy(); X[:,60]=w/2; X[:,61]=-w/2; return X
Xt_=Xs.copy()
w_now=Xt_[:,60]-Xt_[:,61]
base=policy_forward(Worig,Xt_)[5]
d=0.004
up=policy_forward(Worig,set_width(Xt_,w_now+d))[5]; dn=policy_forward(Worig,set_width(Xt_,w_now-d))[5]
da7_dw=(up[:,7]-dn[:,7])/(2*d)
print('turn states: recorded width mean',w_now.mean().round(4),' d a7/d width (per m) median',np.median(da7_dw).round(1),' mean',da7_dw.mean().round(1),' frac negative',(da7_dw<0).mean().round(2))
for wc in [0.06,0.05,0.04,0.03]:
    A=np.clip(policy_forward(Worig,set_width(Xt_,np.full(len(Xt_),wc)))[5],-1,1); B=np.clip(base,-1,1)
    print(f'width set to {wc}: mean |Δa_arm| {np.abs(A-B)[:,:7].mean(0).round(3)}  a7 mean {A[:,7].mean():.2f} (orig {B[:,7].mean():.2f})')
# also check the gripper qpos vs width convention
print('finger obs sample',Otr[0,100,60:62], 'width',Otr[0,100,60]-Otr[0,100,61])
```