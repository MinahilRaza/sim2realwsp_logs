HYPOTHESIS: The target cube is roughly 3× heavier. The policy lifts with a learned implicit payload compensation sized for the light cube. Its fixed gripper-height hold loop then leaves heavy cubes sagging and creeping lower, and in marginal grasps (high or off-centre) the lift stalls or the cube rotates out.

The network contains clean, near-binary "holding" units in the second layer. Unit 125 is −0.74 during reach, −0.67 just before grasp and +0.99 while held (sd 0.01); unit 64 is its mirror image. Both are among the strongest drivers of the vertical command: unit 125 contributes +3.2 mm/step upward per unit activation, so switching it on adds ~5.4 mm/step of lift. These units are a natural gate for a feed-forward payload term, so the policy's own "I'm holding the cube" signal can drive the extra lift the heavier cube needs. Before relying on them I need to know when they switch on: at gripper closure (good, covers lift-off) or only once the cube is already high (would not help stalled lifts like ep 6). I will trace units 125/64/191/218 around grasp in training and target episodes, including failures 6, 15 and 16. Switching on at closure, and staying on in ep 6, would make them a suitable gate; switching only at height would not.

```python
def trace(O,i,ts_):
    _,_,_,_,hh,_ = policy_forward(W0, O[i])
    for t in ts_:
        print(f"  t{t:3d} cz {O[i,t,2]:.3f} ez {O[i,t,47]:.3f} w {O[i,t,56]-O[i,t,57]:.4f} d {np.linalg.norm(O[i,t,7:10]):.3f} | u125 {hh[t,125]:+.2f} u64 {hh[t,64]:+.2f} u191 {hh[t,191]:+.2f} u218 {hh[t,218]:+.2f} uz {uz(policy_act(W0,O[i,t:t+1]))[0]*1e3:+.2f}")
print('train ep 6'); trace(Otr,6,range(88,116,2))
print('target ep 6'); trace(Otg,6,list(range(86,130,4))+[150,200,300,450])
```