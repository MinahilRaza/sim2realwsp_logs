HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle. Robot0 or robot1 therefore ends up stuck radially inward of the bar, mostly with a finger on top of the bar, but sometimes inside the handle loop or resting above it. A secondary effect: it holds the pot about 2.8 cm lower than in training.

The robot0 stuck states outside E4's window fall into two modes.
- **Inside the loop (seed 3).** The gripper descended inside the handle loop: about 6 cm inward, slightly below handle height (-0.4 cm). It sits there for 400+ steps. The window's lower edge (1 cm) excludes it.
- **Drifting upward (seeds 7 and 9).** The arm starts in a normal bar-top stall (gate on, 2.1 cm) but slowly drifts up to about 3.7 cm while staying 4-6 cm inward. It leaves the window there. Nothing visibly holds it, which suggests an equilibrium of the policy's own commands rather than friction.

How to handle each depends on what the policy commands in these states. If it commands "open" in the loop case, its gripper intent could safely extend the gate below 1 cm, because aligned pre-grasp states command "close". In the drift case, a mostly zero command would mean an upward drive cannot help and the window should not be widened. I'll compute the commanded motion and gripper intent for both modes.

```python
def describe_states(e_i, ts_, r=0):
    Ox = O_[e_i, ts_]
    pc = preclip_all(orig, Ox)
    inward_v = -(Ox[:,13+3*r:15+3*r]); uin = inward_v/np.linalg.norm(inward_v,axis=-1,keepdims=True)
    for nm_, Wx in [('orig',orig),('E4',WE4)]:
        cw = cart_of(Ox, policy_act(Wx,Ox), r)
        print(f'  ep{e_i} {nm_}: cmd z {cw[:,2].mean()*1000:+.1f} out {-(cw[:,:2]*uin).sum(-1).mean()*1000:+.1f} mm/step; grip preclip {preclip_all(Wx,Ox)[:,8*r+7].mean():+.2f}; |pre| arm mean {np.abs(pc[:,8*r:8*r+7]).mean():.2f}')
    print(f'  ep{e_i}: other arm grasp frac {ph_[e_i, ts_, 3-r].mean():.2f}, finger qpos {Ox[:,65+50*r].mean():.4f}, eef speed mm/step {np.linalg.norm(np.diff(O_[e_i, ts_[0]:ts_[-1]+1, 54+50*r:57+50*r],axis=0),axis=-1).mean()*1000:.2f}')
print('mode 1 (inside loop, seed 3 t100-450):'); describe_states(3, np.arange(100,450,5))
print('mode 2 (drift up, seed 7 t220-450):'); describe_states(7, np.arange(220,450,5))
print('mode 2 (drift up, seed 9 t160-300):'); describe_states(9, np.arange(160,300,5))
# pre-grasp aligned states (target + train): gripper intent at heights -1.5..1 cm
for env, D in [('TR',tr),('TG',tg)]:
    pg = pregrasp_mask(D, 0); Ox = D['obs'][pg]
    print(f'{env} r0 pregrasp: grip preclip mean {preclip_all(orig,Ox)[:,7].mean():+.2f}, frac<0 {np.mean(preclip_all(orig,Ox)[:,7]<0):.2f}, height pct {np.round(np.percentile(-Ox[:,15],[5,50,95])*100,1)}')
```