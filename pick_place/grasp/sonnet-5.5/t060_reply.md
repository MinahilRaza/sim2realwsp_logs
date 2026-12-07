HYPOTHESIS: The target gripper's command slews about 3x more slowly, so closing lasts 14+ steps. In 5 of the 8 recorded grasp failures (seeds 0, 9, 10, 14, 18) the policy starts the +y/+z carry before contact, because its finger-velocity brake sees only a third of the trained signal. The remaining grasp failures (3, 21, 22) involve pushing or settling motions during the longer closing.

The measured target closing displacements separate the failure types. "Early carry" (+y of 4–5 cm and +z within 14 steps): seeds 0, 9, 10, 14, 18 all fail, while 2, 6, 8, 15 survive, mostly because the gripper was already partly closed when the command came. "Settle down": seeds 5, 11, 12 succeed, seeds 21 and 22 fail without a grasp. "Push in −y": seed 3 tips the carton, 17 grasps. In training, how deep the hand grips does not predict where the open command comes (correlation 0.07), so a deeper settle during the longer closing is not by itself a release risk. E1 targets the dominant early-carry pattern. Its open-loop side effect, continued settling motion during the brake, only matters if the policy has no position feedback while braking. So I will test whether, under E1 during target closing windows, the intended motion corrects a hand that is 2 cm too low, too high, or offset in y. To do that I perturb eef_pos and the gripper-frame carton offset consistently. Restoring motion (up when too low, and so on) would mean the settling self-limits in closed loop and E1's extra settling is benign. No feedback would mean E1 risks pushing into the carton.

```python
def quat2mat(q):
    x,y,z,w=q; return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
# verify milk_to_eef convention on data (lag 1 step)
o=tr['obs'][0]; t=100; R=quat2mat(o[t-1,52:56]); print('check frame: recorded',np.round(o[t,0:3],4),' R^T(milk-eef) prev step',np.round(R.T@(o[t-1,7:10]-o[t-1,49:52]),4))
def shift_hand(obs,dw):
    o=obs.copy()
    for t in range(len(o)):
        R=quat2mat(o[t,52:56]); o[t,49:52]+=dw; o[t,0:3]-=R.T@dw
    return o
res={}
for i in range(20):
    t0=first_close(tg,i)
    if t0 is None: continue
    o=tg['obs'][i,t0+2:t0+12]
    if (o[0,60]-o[0,61])<0.06: continue
    for nm,dw in [('base',np.zeros(3)),('low2',np.array([0,0,-0.02])),('high2',np.array([0,0,0.02])),('y-2',np.array([0,-0.02,0])),('y+2',np.array([0,0.02,0])),('x-2',np.array([-0.02,0,0])),('x+2',np.array([0.02,0,0]))]:
        res.setdefault(nm,[]).append(intended(policy_act(WE1,shift_hand(o,dw))).mean(0))
for nm,v in res.items(): print('E1 closing, hand',nm,'-> intended cm/step',np.round(np.mean(v,0),3))
res0={}
for i in range(20):
    t0=first_close(tg,i)
    if t0 is None: continue
    o=tg['obs'][i,t0+2:t0+12]
    if (o[0,60]-o[0,61])<0.06: continue
    for nm,dw in [('base',np.zeros(3)),('low2',np.array([0,0,-0.02])),('high2',np.array([0,0,0.02]))]:
        res0.setdefault(nm,[]).append(intended(policy_act(W,shift_hand(o,dw))).mean(0))
for nm,v in res0.items(): print('ORIG closing, hand',nm,'-> intended cm/step',np.round(np.mean(v,0),3))
```