HYPOTHESIS: Lower gripper–handle friction in the target. The lever no longer blocks the fingers: target fingers close freely (−0.002 m/step whenever a7 > 0 for most of 5 steps, even at 3.3–4.5 cm width), while training fingers stay blocked at 3–4 cm. So the open-hand-around-the-lever configuration the policy uses for turning collapses, and the network, reading the closing fingers, switches from inward to outward radial push. The hand slides off the lever tip and the handle stalls.

This rules out "squeeze harder" as a fix: in the target, closing the gripper doesn't clamp the lever, the fingers just close (the lever is squeezed out). It suggests the opposite. Keep the fingers open around the lever as they effectively are in training (90% of training turning steps have openings 2.9–3.9 cm), which also keeps the network's gripper_qpos-gated behaviour in its training regime. Before building on that, I'll look at the two target successes (ep 1 and ep 19) next to a failure (ep 3). I'll print finger opening, a7, lever-frame hand position and commanded forces through turning, to see how those episodes kept the hand on the lever.

```python
for e in [1,19,3]:
    L=eef_in_lever(O_tg,e)[0]; vc,_=cmd_actual(O_tg,A_tg,e)
    print('TARGET ep',e,'success',tg['success'][e])
    for t in range(first[e], 260, 8):
        print('%4d hq %.2f hg %.3f fing %.4f a7 %+.2f | rad %5.1f tang %5.1f ax %5.1f | F rad %6.1f tang %6.1f ax %6.1f'%(t,O_tg[e,t,13],O_tg[e,t,6],O_tg[e,t,60],A_tg[e,t,7],*(L[t]*100),*(vc[t]*1000)))
```