HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's approach is a ballistic forward-and-down glide whose close is timed for the tall carton, so on the short carton the first close lands at the top edge and pinches or tips it unless it misses cleanly and a retry lands lower.

The grasp-height table gives a clear target for the gate. In the target successes the carrying grasp sits 2.7-4.3 cm above the origin (1.5-3.1 cm below the top), and half of them cluster at 2.7-3.1 cm, which looks like a physical lower stop. The target grasps that formed at 4.4 cm and above were lost. Training grasps sit at a median of 5.4 cm (2.1 cm below the tall top) and succeed anywhere from 4.5 to 6.5 cm. From fully open, the fingers need about 5-6 steps to reach the carton while the hand sinks a further 1.3-1.6 cm, so a release about 1.4 cm below the top should put the grasp about 2.7-3 cm below it, in the middle of the proven range. That is slightly higher than the saved gate's release, and it matches the record that every close started at or below 4.5 cm succeeded and every close started at or above 5.1 cm failed. I will also raise the gate strength from 6 to 10, because the clamp command reaches +7 in stalled states and the fingers should never close above the top. I will build this variant and compare it with the saved one on three things: the release profile on open-fingered dive states in both environments, sign flips during holds including grasps on tipped cartons, and behaviour on the strongest close commands.

```python
def gate_s(o, d0):
    return o[:,51] - (Z_FLOOR + TOP_RATIO*(o[:,9]-Z_FLOOR)) + d0
C1 = cand_C(d0=0.0114, c=6.0); C2 = cand_C(d0=0.008, c=10.0)
def release_profile(Xbase, W):
    out=[]
    for h_t in (0.07,0.065,0.06,0.055,0.05,0.047,0.045,0.043,0.04,0.035,0.03):
        ff, zz, ge, ce, er = field_at(Xbase, W, h_t, 0.0, 0.8); out.append('%.3f:%+.1f/%.2f'%(h_t, ge, ce))
    return ' '.join(out)
Xb_tr = dive_base_states(tr); Xb_tr = Xb_tr[np.random.RandomState(2).choice(len(Xb_tr), 400, replace=False)]
for nm_,W_ in (('orig',Worig),('C1 saved (d0 .0114, c 6)',C1),('C2 (d0 .008, c 10)',C2)):
    print('%-26s TARGET open-finger dive states, h: mean raw gripper / close frac  '%nm_, release_profile(Xb, W_))
for nm_,W_ in (('orig',Worig),('C1 saved (d0 .0114, c 6)',C1),('C2 (d0 .008, c 10)',C2)):
    print('%-26s TRAIN  '%nm_, release_profile(Xb_tr, W_))
# holds, incl. tipped cartons; strongest close commands
for name,d in (('TRAIN',tr),('TARGET',tg)):
    obs = d['obs'].reshape(-1,64).astype(np.float64); E = d['obs'].shape[0]; tt_ = np.tile(np.arange(500),E)
    g = np.roll(d['phases'][:,:,1].reshape(-1),1); g[tt_==0]=False
    tilt_ = quat_tilt(obs[:,10:14]); m = obs[:,9]-0.8
    ro = raw_out(Worig, obs)[:,7]
    for lab_,mk in (('hold upright near floor', g&(tilt_<30)&(m<0.10)), ('hold lifted', g&(m>=0.10)), ('hold tipped (tilt>45) near floor', g&(tilt_>45)&(m<0.10)), ('orig raw close > 4 and not held', (~g)&(ro>4))):
        if mk.sum()==0: continue
        r1 = raw_out(C1, obs[mk])[:,7]; r2 = raw_out(C2, obs[mk])[:,7]; r0 = ro[mk]
        print('%s %-34s n %5d | close frac orig %.3f  C1 %.3f  C2 %.3f | mean raw orig %+.2f C1 %+.2f C2 %+.2f'%(name, lab_, mk.sum(), (r0>0).mean(), (r1>0).mean(), (r2>0).mean(), r0.mean(), r1.mean(), r2.mean()))
```