HYPOTHESIS: The target pot's body is larger (rim/handles +2.8 cm higher, handles 1.4 cm further out; mass ~unchanged). The approach descent comes almost entirely from robot joint 1 (shoulder pitch) held at the +1 action clip until contact. With the taller pot that saturated shoulder sweep brings the open fingertips down onto the rim before the gripper is over the handle (jam, no grasp). The lift also stops at about the training absolute handle height, leaving the bottom marginal.

The joint analysis localises the descent. During the approach, joint 1 of both arms is saturated at +1 in 99%/93% of steps and supplies about −23 mm of the commanded vertical motion per step. The other joints mostly move the gripper horizontally. Because the action is clipped, how strongly the shoulder acts in the approach is set by the clip, not by the size of the network's output. Any edit that should slow the descent therefore has to bring the joint-1 pre-activation down into the linear range. Next I'll measure the joint-1 pre-activation (robot0 row 1, robot1 row 9) over time in training and target episodes. I'll also identify which input groups keep it high, via a group-wise ablation to the value at the grasp state. That will show whether a moderate, well-justified change can move it below 1 during the approach without affecting the hold.

```python
X = Ro[:, :60]; pcs = np.stack([preclip(X[:, s]) for s in range(60)],1)
Xt = To[:, :60]; pct = np.stack([preclip(Xt[:, s]) for s in range(60)],1)
for j in [1, 9, 3, 11]:
    print('row', j, 'train pre-clip median at steps 0,5,10,15,20,25,30,40,50:', np.median(pcs[:, [0,5,10,15,20,25,30,40,50], j],0).round(2),
          '\n        target:', np.median(pct[:, [0,5,10,15,20,25,30,40,50], j],0).round(2))
# hold
Xh = Otr[m_hold][::10]; ph = preclip(Xh)
print('hold pre-clip row1 pct 10/50/90', np.percentile(ph[:,1],[10,50,90]).round(2), ' row9', np.percentile(ph[:,9],[10,50,90]).round(2))
```