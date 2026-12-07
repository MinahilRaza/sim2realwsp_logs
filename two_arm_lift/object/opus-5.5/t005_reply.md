HYPOTHESIS: The target pot is larger (half-size ~0.084 m vs 0.07): handles are 2.8 cm higher and 1.4 cm further out. The policy may not fully use the gripper→handle offset, so it reaches toward the training handle height/position and grasps miss or close on the wrong part.

In normalised units the step-0 input shift is moderate. The largest components are gripper_to_handle z (+1.1 and +1.2 std) and handle z (+0.4/+0.5 std), so inputs are not saturating and the change is a genuine geometric shift. Next I'll check whether the arms track the moved handles. For each episode I'll print the gripper→handle vector (world frame) at a few time points (steps 10, 20, 30, 40, 60) in target and train. If the residual z offset in target stays near +2.8 cm, i.e. the gripper sits low under the handle, while in train it goes near 0, that confirms the policy does not adapt its reach to the new handle height.

```python
def g2h(O, r):  # gripper r to handle r vector
    sl = F[f'gripper{r}_to_handle{r}']
    return O[..., sl]
for steps in [[0,10,20,30,40,60,100,200]]:
    for r in [0,1]:
        gt = g2h(To, r); gr = g2h(Ro, r)
        print(f'robot{r} median over eps, train vs target  (x,y,z cm)')
        for s in steps:
            print(s, (np.median(gr[:,s],0)*100).round(1), (np.median(gt[:,s],0)*100).round(1),
                  ' |dist| tr', (np.median(np.linalg.norm(gr[:,s],axis=-1))*100).round(1), 'tg', (np.median(np.linalg.norm(gt[:,s],axis=-1))*100).round(1))
```