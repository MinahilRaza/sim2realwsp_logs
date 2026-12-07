HYPOTHESIS: robot0's gripper command ramp in the target runs at about half speed (r = 0.111 against 0.211), so its fingers reach the handle about 7 steps after the policy's state-driven lift/pull begins. Shifting robot0's close decision earlier by a calibrated threshold shift on a[7] (anticipation) restores the training timing.

The robustness check on 100 initial states (training trajectories with the target ramp model) supports a lead of δ ≈ 0.5-0.7. With δ = 0.7, the median time from the original onset to contact returns to 9 steps, exactly the training reference (unedited: 16; δ = 0.5: 11). The grip-site position at contact stays like the reference (1.8 cm of travel after the onset against 2.0, no early contacts). In the training environment the same bias would make robot0 close too early (δ = 0.7: contact 7 steps sooner, 25 of 100 before the onset), so training performance may drop somewhat; that is reported, not scored. Next I will check the side effects of each candidate on all recorded states. F1 only changes a[7], so I will count its sign changes by phase (initial opening, approach, hold, reopen). F2 (velocity-input rescale) changes every output, so I will measure its action changes by phase, especially during slips or contacts, where finger velocities are large and get amplified. That decides whether F2 is a safe complement or should be dropped.

```python
def phase_masks(d, e):
    o=d['obs'][e]; ph=d['phases'][e]; a=d['actions'][e]
    g1st = d['phase_first_step'][e,2]; tc=close_onset(W,o)
    T=np.arange(500)
    pre = T < (tc if tc>0 else 60)
    closing = (T>=tc)&(T<tc+20) if tc>0 else np.zeros(500,bool)
    hold = ph[:,4] & (T>100)
    other = ~(pre|closing|hold)
    return dict(pre=pre, closing=closing, hold=hold, other=other)
def side_effects(Wd, d, nE):
    acc={k:[] for k in ['pre','closing','hold','other']}
    for e in range(nE):
        o=d['obs'][e]; a0=d['actions'][e]; a1=np.asarray(policy_act(Wd,o)); M=phase_masks(d,e)
        for k,m in M.items():
            if m.sum()==0: continue
            acc[k].append(np.c_[np.abs(a1[m,0:7]-a0[m,0:7]).mean(1), np.sign(a1[m,7])!=np.sign(a0[m,7]), np.abs(a1[m,8:15]-a0[m,8:15]).mean(1), np.sign(a1[m,15])!=np.sign(a0[m,15])])
    return {k:np.concatenate(v).mean(0).round(4) for k,v in acc.items() if v}
for nm,Wd in [('F1 d0.6',edit_bias7(W,0.6)),('F2 k1.8',W18),('F2 k2.5',W25)]:
    print(nm,'TARGET', side_effects(Wd,tg,20))
    print(nm,'TRAIN ', side_effects(Wd,tr,100))
```