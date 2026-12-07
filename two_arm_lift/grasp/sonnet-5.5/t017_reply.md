HYPOTHESIS: Robot0's gripper is force-limited in the target environment, so it closes at about half the training speed. The policy senses "fingers have stopped, grasp done" partly through robot0's finger velocity, so it reads the slow target closing as nearly finished and lifts early.

Swapping input groups between the pre-closure state (12 steps before lift) and lift onset in 95 training episodes shows what drives the lift-intent rise (-0.75 → +4.27 mm/step). The largest contributions come from the arms' own joint velocities (+1.16 for robot0, +0.58 for robot1); these are momentum, since lifting begets lifting. Next are robot0's finger velocities (+0.86) and robot1's finger velocities (+0.34). Robot0's finger positions contribute almost nothing (+0.10). So the policy's grasp-complete signal is mainly "the fingers stopped moving", not "the fingers are closed". To test this causally, I will sweep robot0's finger velocity input over states around the grasp:
- 0 (stopped);
- -0.04 (target closing speed);
- -0.07 (training closing speed).

I will do this at a few finger positions and measure the lift intent and gripper command. If lift intent is much higher at -0.04 than at -0.07, the slower target closing is being misread as "nearly done".

```python
def with_r0_fv(obs, v, q=None):
    o=obs.copy(); o[...,67]=v; o[...,68]=-v
    if q is not None: o[...,65]=q; o[...,66]=-q
    return o
# states: train, 12..2 steps before lift onset (closing phase)
St=[]
for e in range(100):
    lf=tr['phase_first_step'][e,4]
    if lf>20: St.append(tr['obs'][e,lf-12:lf+1])
St=np.concatenate(St)
for q in [0.035,0.025,0.015]:
    for vv in [0.0,-0.01,-0.02,-0.04,-0.07,-0.10]:
        a=policy_act(W, with_r0_fv(St, vv, q)); l0,l1=lift_intent(a)
        print(f'q {q:.3f} v {vv:+.2f}: lift0 {l0.mean():+.2f} lift1 {l1.mean():+.2f} sum {(l0+l1).mean():+.2f}  a7 {a[:,7].mean():+.2f}')
# what do finger velocities look like during closing in train vs target (sign: finger0 velocity negative when closing)
for nm,d,eps in [('train',tr,range(100)),('target',tg,range(20))]:
    v=d['obs'][list(eps),:,67]; q=d['obs'][list(eps),:,65]
    closing = (v< -0.005)
    print(nm, 'r0 closing finger vel percentiles', np.percentile(v[closing],[5,25,50,75]).round(3))
    v1=d['obs'][list(eps),:,117]; print(nm,'r1 closing', np.percentile(v1[v1<-0.005],[5,25,50,75]).round(3))
```