HYPOTHESIS: The policy uses robot0's finger velocity as its "fingers still travelling" signal, which keeps the hand in its approach motion during closing and releases the lift when the fingers stop; in the target environment robot0's gripper slews at half rate, so this signal is half as strong, the hand starts lifting before the fingers have clamped handle0, and the grasp is missed or misplaced.

Aligned on the saturation of the close command, the training hand is still descending while the fingers travel (vertical velocity -2.5 mm/step ten steps before, -1.0 three steps before, 0 at saturation) and the handle offset settles at about +5 mm exactly then; the vertical command stays near -18 until about four steps before and then ramps up. So in training the end of the approach and the end of finger travel coincide, and I cannot tell from this alone whether the hand would hold its position or keep sinking if the fingers travelled twice as long, which is what the restored gate will produce in target. I need to test for position feedback: shift the hand in the frozen arrival states by a consistent small displacement (joint angles moved through the fitted Jacobian's pseudo-inverse, hand position and handle offset updated accordingly) and see whether the command opposes the displacement. If lowering the hand by 10-20 mm turns the vertical command towards zero or positive while the fingers still travel, the wait is self-limiting.

```python
J0p=np.linalg.pinv(J0)   # 7x3
def shift_hand(o, dp_mm):
    o2=o.copy(); dp=np.array(dp_mm)/1000.0; dq=J0p@dp
    q=o[19:26]+dq
    o2[19:26]=q; o2[26:33]=np.cos(q); o2[33:40]=np.sin(q)
    o2[54:57]=o[54:57]+dp; o2[13:16]=o[13:16]-dp
    return o2
# check that obs cos/sin fields are cos/sin of joint pos
print('cos/sin consistency', np.abs(np.cos(obs_tr[0,50,19:26])-obs_tr[0,50,26:33]).max(), np.abs(np.sin(obs_tr[0,50,19:26])-obs_tr[0,50,33:40]).max())
def frozen_shift(Wd, speed, shifts, O_all=obs_tr, full0_all=full0_tr):
    res={}
    for sh in shifts:
        acc=[]
        for e in range(O_all.shape[0]):
            f0=full0_all[e]
            if f0<=0 or f0>150: continue
            lo=max(f0-12,0); tb=lo+int(np.argmin(O_all[e,lo:f0+3,56]))
            base=shift_hand(O_all[e,tb], sh)
            O,c,p,v = synth_seq(base, speed, nsteps=28, c_start=-1.0, p_start=0.039)
            sl = slice(4,8) if speed==0.2 else slice(6,14)
            out=raw_out(Wd,O[sl]); acc.append(cart_cmd(out)[0].mean(0))
        res[sh]=np.array(acc).mean(0)
    return res
shifts=[(0,0,0),(0,0,-5),(0,0,-10),(0,0,-20),(0,0,10),(-10,0,0),(-20,0,0),(10,0,0),(0,-10,0),(0,10,0)]
A2=make_A(2.0)
print('hand shift (mm) -> robot0 commanded xyz (mm/step) while fingers travel')
r_ref=frozen_shift(W,0.2,shifts); r_A2=frozen_shift(A2,0.1,shifts)
for sh in shifts:
    print(f" shift {str(sh):14s} ref(orig@train-rate) {np.round(r_ref[sh],1)}   A2@target-rate {np.round(r_A2[sh],1)}")
```