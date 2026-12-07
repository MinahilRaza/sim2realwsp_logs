HYPOTHESIS: The target gripper's fingers are force-limited (weak, about 0.05 m/s). During the final approach the opening finger 1 hits the handle and can't push past it, so the hand jams or hovers beside the handle; a weak hold also degrades the pull. I still need the approach geometry to choose between "open earlier" and "approach differently".

The network check passed: clipped outputs of the forward pass reproduce every recorded action to 3e-8, so all offline counterfactuals on recorded states are exact for the policy side. The contact pattern suggests finger 1 is on the side of the hand facing the handle. The hand approaches with the handle about 4–5 cm away in -y, so as finger 1 opens it may sweep straight into the handle. If so, earlier opening doesn't by itself avoid contact, and the edit must also change where the hand goes. To decide, I'll convert eef_quat (assuming robosuite's xyzw order, which I'll check by testing for a sensible orthonormal frame and a near-constant gripper orientation) into the gripper frame. Then I'll express the handle offset in gripper coordinates along the approach for jam and normal episodes. If jams are the cases where the handle lies along the finger-opening axis during the approach, the problem is geometric contact with the opening finger.

```python
from scipy.spatial.transform import Rotation as Rot
qi = OBS_FIELDS['eef_quat']; qs = OBS_FIELDS['eef_quat_site']
print('quat sample', O[0,0,qi].round(3), O[0,0,qs].round(3), O[0,100,qi].round(3))
def to_local(Ob,i,t,quat_slice=qs):
    R = Rot.from_quat(Ob[i,t,quat_slice]).as_matrix()  # xyzw assumed
    return R.T @ Ob[i,t,h2e], R
R = Rot.from_quat(O[0,0,qs]).as_matrix(); print('R t0 ep0\n', R.round(3))
for nm,Ob,i in [('train',O,7),('target',Ot,7),('target',Ot,5),('target',Ot,14),('train',O,14)]:
    print(nm,i)
    for t in [26,30,34,38,42,46,50,56,62]:
        l,_ = to_local(Ob,i,t)
        print(f'   t{t} local h2e [{l[0]:+.3f},{l[1]:+.3f},{l[2]:+.3f}]  g {Ob[i,t,60]:.3f},{Ob[i,t,61]:+.3f}')
```