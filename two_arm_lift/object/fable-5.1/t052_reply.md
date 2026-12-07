HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's approach descends on a fixed-timed profile that in training clears the loop by ~2 cm but in the target lands the fingertips on the loop (eef ≤2.2 cm above the handle plane while still >2.5 cm inboard), after which the arm stalls pushing down against friction.

The descent is spread over dozens of hidden units that flip sign between approach and lift, and the arm actions are largely saturated, so scaling W2 columns is not a clean lever. The successes (seed 13: up −30 at out +53, −8 at out +1) versus failures (seed 3: up −20 at out +67) show the stall is decided by descent getting ahead of the outward motion; I need to know which inputs the network uses as its height/progress feedback. I now measure the network's joint-space feedback gains on the approach states: finite differences of each arm's actions with respect to each perceived joint angle (pos+cos+sin consistently), giving a 7×7 gain matrix per arm. Strongly negative diagonal gains would mean the network tracks a joint trajectory (so a per-joint perception shift can raise the path); if gains are weak/off-diagonal the height is encoded elsewhere (velocities/gripper state), and I will test those next.

```python
def shift_joint(O, which, j, d):
    O2=O.copy(); qs=19 if which==0 else 69
    q=O2[:,qs+j]+d; O2[:,qs+j]=q; O2[:,qs+7+j]=np.cos(q); O2[:,qs+14+j]=np.sin(q); return O2
d=0.03
for which in [0,1]:
    G=np.zeros((7,7))
    for j in range(7):
        ap=policy_act(W,shift_joint(O,which,j,+d)); am=policy_act(W,shift_joint(O,which,j,-d))
        cols=slice(0,7) if which==0 else slice(8,15)
        G[:,j]=((ap-am)[:,cols]).mean(0)/(2*d)   # da_i / dq_j  (1/rad)
    print(f'arm {which} gain matrix da_i/dq_j (rows i=action joint, cols j=perceived joint), units 1/rad:')
    print(G.round(1))
    # also effect on intended eef z-motion of shifting each joint by +0.03
    for j in range(7):
        ap=policy_act(W,shift_joint(O,which,j,+d)); i_=intended_batch(O,ap,which); base=base0 if which==0 else base1
        print(f'   shift q{j} +0.03 rad: d eef motion (x,y,z) mm/step', (1000*(i_-base).mean(0)).round(2))
```