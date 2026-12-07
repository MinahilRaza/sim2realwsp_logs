HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

In prolonged static stalls the policy's gripper output drifts toward neutral and the fingers settle half-closed (qpos 0.015–0.029 after ~60–80 static steps in seed 0; seed 9 closes fully at t=321), so a 0.030 threshold would also switch the float off in such stretches; at every stall onset, however, the fingers are fully open (≥0.035). A threshold of 0.025 excludes the initial half-open home pose (0.0208, 4 mm margin at the 2 mm transition width) and fully closed fingers, but keeps the float active for mostly-open fingers (a 4.4 cm opening still straddles the 2 cm bar). I will build candidate 3 with gq_thr=0.025 and run the full offline battery against candidate 2: gate activity in the first 10 steps, gate-on fraction by task phase in training (pre-grasp approach / grasped / holding), coverage of target stall onsets, action deviation in gate-off states, and the net joint-space lift command when on.

```python
W3 = build_float2(d0_saved, d1_saved, vthr=0.012, gq_thr=0.025)
g0_tg3, g1_tg3 = gate_act(O_tg, W3); g0_tr3, g1_tr3 = gate_act(O_tr, W3)
def battery(Wt, g0t, g1t, g0r, g1r, label):
    print('=====', label)
    print(' early (t<10) gate-on steps: target', int((g0t[:,:10]>0).sum()), int((g1t[:,:10]>0).sum()), ' train', int((g0r[:,:10]>0).sum()), int((g1r[:,:10]>0).sum()))
    # training phase fractions
    for r,garr in ((0,g0r),(1,g1r)):
        on_ = garr>0; grasped = PH_tr[:,:,2+r]; lifted = PH_tr[:,:,4]
        # pre-grasp approach: before first grasp of that arm
        first_g = np.where(grasped.any(1), grasped.argmax(1), 500)
        tt = np.arange(500)[None,:]; pre = tt<first_g[:,None]
        print(f' train arm{r}: on frac pre-grasp {on_[pre].mean():.4f}, grasped {on_[grasped].mean():.4f}, lifted {on_[lifted].mean():.4f}, total on steps {int(on_.sum())}, eps with any on {int(on_.any(1).sum())}')
    # target stall onset coverage (stall onsets from dtg with t0>0)
    cov=[]
    for _,rw in dtg.iterrows():
        if rw.t0==0: continue
        e = int(np.where(tg['seed']==rw.seed)[0][0]); garr = g0t if rw.arm==0 else g1t
        cov.append(garr[e,int(rw.t0):int(rw.t0)+int(rw.burst)].mean()>0)
    print(' target stall onsets covered (mean gate>0 over burst):', int(np.sum(cov)), '/', len(cov))
    # action deviation where gate off (both arms) in train and target
    for lab,O,g0_,g1_ in (('train',O_tr,g0r,g1r),('target',O_tg,g0t,g1t)):
        ao = policy_act(Worig, O.reshape(-1,119)); an = policy_act(Wt, O.reshape(-1,119))
        off = ((g0_<0)&(g1_<0)).reshape(-1)
        da_ = np.abs(an-ao)[off]
        print(f' {lab}: gate-off states {off.mean():.3f}; mean|da| {da_.mean():.4f}, 95% {np.quantile(da_,0.95):.3f}, max {da_.max():.3f}')
        on0 = (g0_>0).reshape(-1)
        if on0.any(): print(f'    arm0 on: mean new a[1] {an[on0,1].mean():.2f} (orig {ao[on0,1].mean():.2f}), a[5] {an[on0,5].mean():.2f} (orig {ao[on0,5].mean():.2f})')
battery(Wcur, g0_tg, g1_tg, g0_tr, g1_tr, 'cand2 (saved)')
battery(W3, g0_tg3, g1_tg3, g0_tr3, g1_tr3, 'cand3 gq>0.025')
```