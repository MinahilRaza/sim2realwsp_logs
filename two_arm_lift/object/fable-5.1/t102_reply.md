HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

The remaining early gate-on steps in candidate 3 are genuine stall onsets (hand at −18 mm, fingers open, t=6–9), so the t=0 artefact is fully removed, and the pre-grasp on-fraction in grasping training arms stays ~6–7% (median 8 steps per episode, mostly at the natural contact pause). The cost of the two extra repurposed units shows up as more gate-off states with some |da| > 0.2 (7.4% → 10.6% in training). Before choosing, I will check where these deviations fall: per task phase (approach / grasped / holding) and per action component, and whether they are a systematic bias (harmful during the hold, where a constant joint bias could tilt or lower the pot) or zero-mean scatter, for both candidates and the original removed-unit set.

```python
def phase_dev(Wt, label):
    ao=policy_act(Worig,O_tr.reshape(-1,119)); an=policy_act(Wt,O_tr.reshape(-1,119)); da_=(an-ao)
    g0_,g1_=gate_act(O_tr,Wt); off=(np.maximum(g0_,g1_)<-0.9).reshape(-1)
    hold=(PH_tr[:,:,4]&PH_tr[:,:,2]&PH_tr[:,:,3]).reshape(-1); grasp=(PH_tr[:,:,2]|PH_tr[:,:,3]).reshape(-1)&~hold
    appr=~grasp&~hold
    print('=====',label)
    for nm,m in (('approach',appr&off),('grasped',grasp&off),('hold',hold&off)):
        d=da_[m]; print(f' {nm:9s} n={m.sum():6d} mean|da| {np.abs(d).mean():.4f}  frac max>0.2 {(np.abs(d).max(1)>0.2).mean():.4f}  bias per comp (x100):', np.round(d.mean(0)*100,1).tolist())
        print('            std per comp (x100):', np.round(d.std(0)*100,1).tolist())
phase_dev(Wcur,'cand2'); phase_dev(W3,'cand3')
```