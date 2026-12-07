HYPOTHESIS: the target grasp fails at one specific moment: when the handle reaches its end stop and the pull begins, finger 1 is thrown to its open limit and the hand shifts 1.3 cm in y and 1 cm in z relative to the handle. Something at that instant (a force on the finger, or a changed hand–handle geometry) differs from training.

The a7 statistics show the policy's design: it keeps the hand wide open (width ≈ 0.06) while turning the handle, then closes (a7 ≈ +0.5) after the turn. In the target the final width is 0.041 instead of 0.032, and the correlation between a7 and width is weaker. I'll zoom to single-step resolution around the slip in several target episodes: finger states, hand–handle offsets, hinge, a7 and arm action magnitudes. The aim is to see what causes the slip: a grasp that is still closing, or a load from pulling.

```python
np.set_printoptions(linewidth=250, precision=4, suppress=True)
def zoom(O,A,i,t0,t1):
    ts=np.arange(t0,t1)
    print(" t     ",ts)
    print(" q1    ",O[i,ts,60]); print(" q2    ",O[i,ts,61]); print(" gv1   ",O[i,ts,62])
    print(" h2e_x ",O[i,ts,10]); print(" h2e_y ",O[i,ts,11]); print(" h2e_z ",O[i,ts,12])
    print(" handle",O[i,ts,hq]); print(" hinge ",O[i,ts,hg]); print(" a7    ",A[i,ts,7]); print(" |a_arm|",np.linalg.norm(A[i,ts,:7],axis=1))
# find slip moment per target ep: first t where q1 jumps >0.006 in one step after handle>1.0
for i in [0,3]:
    q1=O_tg[i,:,60]; h=np.abs(O_tg[i,:,hq])
    jumps=np.where((np.diff(q1)>0.004)&(h[:-1]>1.0))[0]
    print("target ep",i,"jump steps",jumps[:5])
    t=jumps[0]
    zoom(O_tg,A_tg,i,t-8,t+8)
# train ep3: same window around handle>1.5
```