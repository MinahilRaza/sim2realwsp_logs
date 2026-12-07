HYPOTHESIS: the target adds a constant +1.0 cm bias in x (and nothing in y or z) plus independent Gaussian noise of 3 mm per axis to cube_pos and gripper_to_cube_pos, and the bias makes the policy grasp the cube about 1 cm off-center in x, so the cube slips out of the gripper.

The bias is now estimated very precisely: +0.0100 m in x (SE 0.0001), and 0.0000 in y and z. The noise is white and Gaussian, σ = 0.0030 on each axis, with the same realisation in cube_pos and g2c. The earlier joint-3 mismatch at t<5 (−0.018 against an expected 0) is probably noise: the synthetic prediction for the full bias at t<5 is +0.063, and the observed original shift of +0.048 is consistent with that, given SE ≈ 0.01. To tie the bias to the actual failures, I'll compare where the cube sits in the gripper in x (true g2c_x = observed − 0.010 in the target) at the end of the lift, between training successes and failures and the target episodes. If the failing target episodes are grasped far more off-center than training allows, that links the bias to the mechanism.

```python
# grasp offset at the time the cube first exceeds lift height +10 steps (held phase), per episode
def grasp_x(O, R, succ_mask=None, shift=0.0):
    out=[]
    for e in range(O.shape[0]):
        lifted = np.where(O[e,:,2]>0.84)[0]
        if len(lifted)==0: out.append(np.nan); continue
        t = min(lifted[0]+10, 499)
        # average obs g2c over a short window to reduce noise
        w = O[e,max(t-3,0):t+4,7:10].mean(0)
        out.append(w[0]-shift)
    return np.array(out)
gx_tr = grasp_x(O_tr,R_tr)
gx_tg = grasp_x(O_tg,R_tg,shift=0.010)     # true g2c_x in target
sct = tr['success'].astype(bool)
print('TRAIN true g2c_x at lift+10: success mean/std', np.nanmean(gx_tr[sct]).round(4), np.nanstd(gx_tr[sct]).round(4),
      ' failure', np.round(gx_tr[~sct],4))
print('train |g2c_x| percentiles (succ):', np.nanpercentile(np.abs(gx_tr[sct]),[50,90,100]).round(4))
for e in range(20):
    print(e, 'tg succ', int(tg['success'][e]), ' true g2c_x target %.4f' % gx_tg[e], ' (train matched %.4f)' % gx_tr[e], ' obs-g2c_x target %.4f' % (gx_tg[e]+0.010))
# final-state view: how long was cube held (steps with z>0.84) per target ep
print('steps lifted tg:', (O_tg[:,:,2]>0.84).sum(1))
print('steps lifted tr[:20]:', (O_tr[:20,:,2]>0.84).sum(1))
```