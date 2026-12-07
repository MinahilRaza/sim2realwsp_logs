HYPOTHESIS: the target differs only in cube or contact physics (free-space arm and gripper motion are identical to float noise), most plausibly a heavier cube or other contact change that shows as an extra downward load and a different grasp settling (cube yaw, finger asymmetry).

Free-space dynamics agree to about 1e-7, so the difference is contact-related. The mean hold-phase action shifts (joint 1 down, joints 3 and 5 up) have the sign pattern of an extra vertical force at the end effector, and the cube is held 3 mm lower on average with larger finger gap and yaw offsets. To separate mass from friction or contact softness, I'll measure how far the cube moves and rotates during the grasp (x, y, yaw displacement between before-contact and settled-hold), matched in train vs target, and look at the normalisation constants to see which inputs the policy amplifies.

```python
print({k: (NORM[k].shape if hasattr(NORM[k],'shape') else NORM[k]) for k in NORM})
om = np.asarray(NORM['obs_mean']); ov = np.asarray(NORM['obs_var'])
sd = np.sqrt(ov + float(np.asarray(NORM['epsilon'])))
for k,s in OBS_FIELDS.items():
    print(k, 'mean', om[s].round(3)[:4], 'sd', sd[s].round(4)[:4])
# cube displacement during grasp
def cube_disp(O, E, tmid=150):
    out=[]
    for e in range(E):
        c0 = O[e,60,0:2]; c1 = O[e,tmid,0:2]
        y0 = yaw(O[e,60,3:7]); y1 = yaw(O[e,tmid,3:7])
        dy = (np.degrees(y1-y0)+180)%360-180
        out.append((np.linalg.norm(c1-c0)*1000, dy))
    return np.array(out)
dtr = cube_disp(O_tr,20); dtg = cube_disp(O_tg,20)
print('ep  xy-disp(mm) tr/tg   yaw-change(deg) tr/tg')
for e in range(20): print(e, dtr[e,0].round(1), dtg[e,0].round(1), '|', dtr[e,1].round(1), dtg[e,1].round(1))
print('mean |yaw change| tr', np.abs(dtr[:,1]).mean().round(1), 'tg', np.abs(dtg[:,1]).mean().round(1), ' mean xy tr', dtr[:,0].mean().round(1), 'tg', dtg[:,0].mean().round(1))
```