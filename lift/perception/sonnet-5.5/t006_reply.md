HYPOTHESIS: the cube is shifted about +1 cm in x in the target, and the grasp it produces is abnormal (fingers close to about 0.01 instead of about 0.028 while holding), so the cube slips out later.

In episode 10 the target fingers hold at a total opening of about 0.02 m, while the matched training episode holds at about 0.058. That is incompatible with a 4 cm cube between flat pads. The finger opening then creeps down until the cube falls at about t=175. Either the cube is being held in an odd way (a corner, or tilted), or the finger observation differs. I'll check the finger opening, cube height and cube orientation during the hold phase across all matched episodes, split into success and failure.

```python
from scipy.spatial.transform import Rotation as Rot
def tilt(q):  # q xyzw -> angle of cube z-axis from vertical (deg)
    R = Rot.from_quat(q).as_matrix()
    return np.degrees(np.arccos(np.clip(R[...,2,2],-1,1)))
print("ep | succ_tg succ_tr | t=130: fing sum tg/tr | cube z tg/tr | tilt tg/tr | g2c tg | min fing sum over t>100 tg")
for e in range(20):
    t=130
    fs_tg = O_tg[e,t,56]-O_tg[e,t,57]; fs_tr = O_tr[e,t,56]-O_tr[e,t,57]
    print(e, int(tg['success'][e]), int(tr['success'][e]), round(fs_tg,4), round(fs_tr,4),
          O_tg[e,t,2].round(3), O_tr[e,t,2].round(3), tilt(O_tg[e,t,3:7]).round(1), tilt(O_tr[e,t,3:7]).round(1),
          O_tg[e,t,7:10].round(3), (O_tg[e,100:,56]-O_tg[e,100:,57]).min().round(4))
# all train eps: finger sum at t=130 distribution
fs = O_tr[:,130,56]-O_tr[:,130,57]
print('train finger sum t=130: ', np.percentile(fs,[0,10,50,90,100]).round(4))
fs2 = O_tg[:,130,56]-O_tg[:,130,57]
print('target finger sum t=130:', np.sort(fs2).round(4))
```