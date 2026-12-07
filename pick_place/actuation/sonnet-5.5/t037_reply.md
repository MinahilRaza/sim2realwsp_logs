HYPOTHESIS: some target failures come from the policy's release rule depending on joint configuration (arm pose over the target bin), so path differences matter, whereas the gripper chatter at the carton (eps 1, 9 and 10) comes from the velocity gate and the finger-width and finger-velocity channels.

In ep 13 the release is driven by the joint-position group (-1.2 to -1.8 as the arm swings over the bin) and not by velocity. In the target the hand has swung out to x of about 0.22 and was still at x=0.14 when y reached 0.17, so it released at the wrong x. That is a path difference, not a channel misreading, and I cannot fix it directly. The grasp-no-lift episodes are different: the gripper keeps opening and closing at the carton. I will decompose a7 around the chatter in target ep 9 (t=96-136) and compare the original pre-clip a7 with candidate A on the same observations. If the swings come mainly from the velocity, finger-velocity and finger-width terms, then candidate A should reduce the zero crossings on this recorded sequence. If they come from the width loop, a gripper-gain reduction would be needed on top.

```python
import numpy as np
decomp2(O_tg,9,96,140,2,'TARGET')
# zero-crossing counts of a7 pre-clip over the grasp-attempt windows of failing episodes, original vs candidate A (open-loop on recorded obs)
wins={9:(80,200),10:(120,250),1:(150,300),2:(20,160),16:(20,160)}
print('ep: sign flips of a7 pre-clip (orig -> candA) in window')
for ep,(a,b) in wins.items():
    po=a7_pre(W,O_tg[ep,a:b]); pc=a7_pre(Wcur,O_tg[ep,a:b])
    f=lambda p:(np.sign(p[1:])!=np.sign(p[:-1])).sum()
    print(f'  ep{ep}: {f(po)} -> {f(pc)}   mean a7pre {po.mean():+.2f} -> {pc.mean():+.2f}')
```