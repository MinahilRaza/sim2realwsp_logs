HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's ballistic approach closes at a height timed for the tall carton, so on the short carton the first touch comes at the top edge and tips or pinches it; far cartons, where the hand arrives steeply tilted, are hit hardest.

The unit check confirms the choice of the two repurposed units. Unit 229 in the first hidden layer is the third least important of 256 (rms action change 0.017 when mean-ablated, median unit 0.025), and unit 190 in the second is the second least important (0.0135 against a median of 0.033). The stored means used for the ablation match the recomputed ones to within 0.005. I also resolved the sideways-offset worry. The +1.3 to +1.5 cm offset I measured in the gripper frame is mostly the height of the hand projected onto its rolled closing axis; in the horizontal plane the carton sits within a few millimetres of the centre between the open fingers. So the open-handed descent is centred. I will now build the final gate: release about 1.7 cm below the estimated top, strength 10. I will compare its release profile and stage-wise effects against the saved version and the original, check it episode by episode on the target recordings, and save it if the numbers are as intended.

```python
C3 = cand_C(d0=0.011, c=10.0)
for nm_,W_ in (('C1 saved (d0 .0114, c 6)',C1),('C3 (d0 .011, c 10)',C3)):
    print('%-26s TARGET '%nm_, release_profile(Xb, W_))
    print('%-26s TRAIN  '%nm_, release_profile(Xb_tr, W_))
# per-episode check on target recordings: where does the edited policy first allow a close before contact?
rows=[]
for e,s in enumerate(seeds):
    o = tg['obs'][e].astype(np.float64); fm = first_move(tg,e); h = o[:,51]-o[:,9]
    r0 = raw_out(Worig, o)[:,7]; r3 = raw_out(C3, o)[:,7]
    pre = np.arange(500)<fm
    n_close_orig = int(((r0>0)&pre&(np.arange(500)>20)).sum()); n_close_new = int(((r3>0)&pre&(np.arange(500)>20)).sum())
    idx = np.where((r3>0)&pre&(np.arange(500)>20))[0]
    hc_new = h[idx[0]] if len(idx) else np.nan
    idx0 = np.where((r0>0)&pre&(np.arange(500)>20))[0]
    rows.append((s, bool(tg['success'][e]), fm, h[fm-1], n_close_orig, n_close_new, h[idx0].max() if len(idx0) else np.nan, hc_new, np.abs(np.clip(raw_out(Worig,o[21:fm])[:,:7],-1,1)-np.clip(raw_out(C3,o[21:fm])[:,:7],-1,1)).mean()))
print(pd.DataFrame(rows, columns=['seed','succ','first_move','h_at_move','precontact_close_steps_orig','precontact_close_steps_C3','highest_close_h_orig','first_close_h_C3','arm_dact_mean']).round(3).to_string())
stage_effect_W = lambda d,name,W: None
def stage_effect2(d, name, W):
    obs = d['obs'].reshape(-1,64).astype(np.float64); E = d['obs'].shape[0]
    ro = raw_out(Worig, obs); re_ = raw_out(W, obs); ph = d['phases'].reshape(-1,6)
    fm = np.array([first_move(d,e) for e in range(E)]); tt_ = np.tile(np.arange(500), E); ee = np.repeat(np.arange(E), 500)
    pre = tt_ < fm[ee]; m = obs[:,9]-0.8
    grasp = np.roll(ph[:,1],1); grasp[tt_==0]=False; lifted = grasp&(m>0.10)
    placed = np.roll(ph[:,4],1)&~grasp; placed[tt_==0]=False
    for k,mk in {'pre-contact':pre,'hold near floor':grasp&~lifted,'hold lifted':lifted,'placed, hand free':placed,'other':~pre&~grasp&~placed}.items():
        darm = np.abs(np.clip(ro[mk,:7],-1,1)-np.clip(re_[mk,:7],-1,1))
        print('  %s %-18s n %6d | close frac orig %.3f new %.3f | arm |d action| mean %.3f p95 %.3f'%(name,k,mk.sum(),(ro[mk,7]>0).mean(),(re_[mk,7]>0).mean(),darm.mean(),np.quantile(darm,.95)))
stage_effect2(tr,'TRAIN',C3); stage_effect2(tg,'TARGET',C3)
```