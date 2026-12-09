HYPOTHESIS: In the target the box is regularly over-rotated past the goal yaw: 29% of the time e < -5°, versus 4.5% in training, with 3.5 yaw-error sign changes per rollout versus about 0-1. The likely cause is the extra latency and the ±0.15 velocity cap in the base command path, which make the robot keep turning and pushing the box after the policy wants to stop. The reverse correction then takes a long time.

The yaw statistics confirm an overshoot mechanism. For the same starts and goals, training rollouts rotate the box CCW and stop near e ≈ 0 (min e mostly ≥ -9°). Target rollouts overshoot to -26° to -180° and then oscillate. To find out what drives the overshoot, I will examine the first over-rotation event in a few target rollouts (0, 2, 5, 15). In a window around the moment e crosses 0, I will show e, the box yaw rate, near_box, the raw yaw-rate and arm actions, the commanded and measured yaw rate and lateral velocity, and the forearm-to-box vector. If the box keeps rotating while the policy has already reversed its commands (measured velocity still in the old direction), latency is the culprit. If the policy itself keeps commanding rotation past e = 0, the cause lies in how it anticipates the stop, i.e. its learned 'brake point' relies on faster dynamics. If the box keeps rotating with no contact, the real box itself slides further.

```python
def window(k, center, before=60, after=90, every=6):
    p=P[k]; c=C[k]; o=arr(p,'obs',46)
    e=np.rad2deg(np.arctan2(o[:,44],o[:,45]))
    by=np.unwrap(p['box_yaw'].values); tt=p['t'].values-p['t'].values[0]
    byr=np.gradient(np.convolve(by,np.ones(9)/9,'same'), tt)
    raw=arr(p,'raw',8); cv=arr(c,'cmd_vel',3); lv=arr(c,'lin_vel_b',3); av=arr(c,'ang_vel_b',3)
    ph=tg['phases'][k,:len(p)]
    idx=np.arange(max(0,center-before), min(len(p),center+after), every)
    return pd.DataFrame({'t':tt[idx].round(2),'e':e[idx].round(1),'boxyawrate':np.rad2deg(byr[idx]).round(1),'near':ph[idx,0].astype(int),
        'gx':o[idx,31].round(2),'gy':o[idx,32].round(2),'r0':raw[idx,0].round(1),'r1':raw[idx,1].round(1),'r2':raw[idx,2].round(1),'cvx':cv[idx,0].round(2),'cvy':cv[idx,1].round(2),'cwz':cv[idx,2].round(2),
        'mvx':lv[idx,0].round(2),'mvy':lv[idx,1].round(2),'mwz':av[idx,2].round(2),'r3':raw[idx,3].round(1),'r4':raw[idx,4].round(1),'r5':raw[idx,5].round(1),'r6':raw[idx,6].round(1),'r7':raw[idx,7].round(1),
        'ex':o[idx,19].round(2),'ey':o[idx,20].round(2)})
for k in [0,2]:
    o=tg['obs'][k,:int(tg['length'][k])]; e=np.arctan2(o[:,44],o[:,45]); i0=np.where(e<0)[0][0]
    print('target',k,'first e<0 at step',i0); print(window(k,i0).to_string())
```