HYPOTHESIS: in the target the cube gets tipped over an edge during the grasp (not lifted), because a lateral finger push meets more resistance (higher cube-table friction or a heavier cube), so it rolls instead of sliding, and the failures cluster at max cube z of about 0.832.

Three of four target failures end with the cube's maximum height at 0.832-0.833, which is almost exactly the height of the cube centre when balanced on an edge at 45° (half-diagonal 0.0304-0.0318 m above the table). Training failures are different: they lifted at about step 100 and dropped later. To test this, I'll compute the cube tilt from its quaternion (x, y components) through the first grasp for the failing target episodes and their training twins.

```python
def tilt_deg(q):  # q = x,y,z,w ; tilt of cube z-axis from vertical
    x,y,z,w = q[...,0],q[...,1],q[...,2],q[...,3]
    cz = 1-2*(x**2+y**2)
    return np.degrees(np.arccos(np.clip(cz,-1,1)))
for e in [6,15,16,18]:
    print(f'ep{e}: t | tilt tr/tg (deg) | cube z tr/tg | eef z tr/tg | gap tr/tg')
    for t in list(range(84,150,6)):
        print(t, tilt_deg(O_tr[e,t,3:7]).round(1), tilt_deg(O_tg[e,t,3:7]).round(1), '|', O_tr[e,t,2].round(3), O_tg[e,t,2].round(3), '|', O_tr[e,t,47].round(3), O_tg[e,t,47].round(3), '|', (O_tr[e,t,56]-O_tr[e,t,57]).round(3), (O_tg[e,t,56]-O_tg[e,t,57]).round(3))
mt_tr = np.array([tilt_deg(tr['obs'][e,60:200,3:7]).max() for e in range(100)])
mt_tg = np.array([tilt_deg(tg['obs'][e,60:200,3:7]).max() for e in range(20)])
print('max tilt in steps 60..200: train quantiles', np.percentile(mt_tr,[50,75,90,95,100]).round(1), ' n>20deg', (mt_tr>20).sum(), '/100')
print('target tilt', mt_tg.round(1))
```