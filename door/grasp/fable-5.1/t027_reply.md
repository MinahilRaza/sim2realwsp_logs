HYPOTHESIS: the target gripper's finger force limit is much lower, so finger 1 is blocked by the lever when the fingers open at the handle; the policy then deadlocks because its arm motion (move forward/down to turn the lever) is gated on seeing the fingers open (gripper_qpos), which never happens—plus pull slips that reduce efficiency

In target 19 and 17 (fingers opened at hy≈−0.015/−0.02, i.e. more centred) the weak finger still opened fully and the episodes succeeded, whereas in ep 5 the pad met the lever at hy≈−0.027 and stayed blocked at 0.023; the training twin in the same geometry proceeded to move forward/down and turn the lever while in the target the arm commands differ (joints 1–2 ≈0.3/0.1 instead of 0.8/1.0) and the hand stalls for 100+ steps. I will test the gating hypothesis causally: run forward passes on target ep 5 observations at t=60–120 with the gripper joint inputs replaced by "open" values (0.037, −0.037, 0, 0) and compare the arm actions with the recorded ones and with the training twin's; I will also perturb the handle angle and eef–handle offsets separately to see which inputs control the stall.

```python
W=current_weights()
o=tg['obs'][5]; a_rec=tg['actions'][5]
pred=policy_act(W,o)
print('forward pass reproduces recorded actions? max abs diff', np.abs(pred-a_rec).max())
ts=np.arange(60,125,8)
base=o[ts].copy()
def cf(mod):
    oo=base.copy(); mod(oo); return policy_act(W,oo)
A0=policy_act(W,base)
def set_grip(oo): oo[:,60]=0.037; oo[:,61]=-0.037; oo[:,62:64]=0
def set_handle(oo): oo[:,13]=0.45
def set_off(oo): oo[:,10:13]=np.array([-0.006,-0.015,0.010]); oo[:,7:10]+=0  # handle offset like training turn
A_grip=cf(set_grip); A_handle=cf(set_handle); A_off=cf(set_off)
print('recorded (target ep5) actions a[0:8] mean over t=60..124:', np.round(A0.mean(0),2))
print('grip->open                                 :', np.round(A_grip.mean(0),2))
print('handle->0.45                               :', np.round(A_handle.mean(0),2))
print('offset->training-like                      :', np.round(A_off.mean(0),2))
print('train twin ep5 actions mean t=60..90       :', np.round(tr['actions'][5][60:90].mean(0),2))
```