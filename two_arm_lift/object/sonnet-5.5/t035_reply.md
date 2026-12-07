HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The approach is a velocity-mode descent through a saturated shoulder plus lateral feedback on the gripper-to-handle vector. With the bar 2.8 cm closer below the gripper and 1.4 cm farther out, the lateral feedback has about 10 fewer steps to close a larger gap, and the fingers land on the bar/rim.

The six-joint "up without the shoulder" direction is badly conditioned (387-487 rad/m, sign flips between states), which confirms that the Panda cannot move vertically without its shoulder pitch. Output-side vertical edits are therefore a dead end. A lever that works with the network's structure instead of against it is its lateral feedback. It already responds to misalignment with about 0.3 mm outward command per mm, and only about 0.1 mm extra descent per mm. Amplifying how strongly the network reads the horizontal gripper-to-handle offset (W0 columns of g2h x, y for both arms, scaled by k) should align the gripper faster while the descent stays nearly unchanged. Because the normalisation is centred near the grasp offset, the change around the grasp/hold point should be small. I'll test k = 1.5, 2, 3, 4 in the surrogate on both geometries. Success means the target crossing misalignment approaches training's (about -2 cm, a large fraction of both arms within 3 cm) without failures to descend.

```python
def edit_g2h_lat(Wd, k, cols=(13,14,16,17)):
    W2=copy.deepcopy(Wd); W0=W2['W0'].copy()
    for c in cols: W0[:,c]*=k
    W2['W0']=W0; return W2
for k in [1.5,2,3,4]:
    Wc=edit_g2h_lat(Wt,k)
    r1,_,_=crossing_stats(Wc,init_tg,T=80); summarize(r1,f'g2h-lat x{k} | TARGET')
    r2,_,_=crossing_stats(Wc,init_tr,T=80); summarize(r2,f'g2h-lat x{k} | TRAIN ')
```