HYPOTHESIS: The network's lift trigger is mainly a "robot0 fingers have stopped" detector on the finger-velocity input plus arm/time cues; the half-speed target gripper makes slowly closing fingers read as stopped, so the lift starts before contact; amplifying the perceived robot0 finger velocity recalibrates the detector (k=2 reproduces training-like perception in the target, k≈3 also overrides the time cue at the cost of out-of-range perception during the fast opening).

The lift-suppression effect of the qvel pathway is spread over many hidden units (top unit −0.13 of −1.15) and the units that matter most for the lift (22, 52, 18, 114) are also the ones driving the early-approach joint-2 response, so a unit-selective edit cannot cleanly separate the two uses; I will therefore stay with the whole-pathway scaling and choose k by the integrated effect. The quantity that decides whether the handle is lost is the net upward joint-1 command accumulated between the arm reaching its lowest point and finger contact. I compute, for each target closing phase, the cumulative joint-1 action of robot0 (negative = lift) from close+6 to contact for k ∈ {1, 2, 2.5, 3} and the same statistic in training (reference), plus the robot1 counterpart. If k ≈ 2.5-3 brings the target's pre-contact lift accumulation to the training level in all 15 closing episodes, that is the edit to save.

```python
def precontact_sum(obs, T, Wk, start_off=6, comp=1):
    out=[]
    for e in range(obs.shape[0]):
        c=int(T.close0[e]); ct=contact_step(obs,e,T)
        if c<0 or ct<0 or ct-c<=start_off: out.append(np.nan); continue
        a=act(Wk,obs[e][c+start_off:ct]); out.append(a[:,comp].sum())
    return np.array(out)
print('cumulative robot0 joint-1 action from close0+6 to contact (negative = lift). TRAIN k=1 ref:')
ref=precontact_sum(tr['obs'],T_tr,W); print('  train: mean %.2f, median %.2f, 10th pct %.2f, frac< -2: %.2f (n=%d)'%(np.nanmean(ref),np.nanmedian(ref),np.nanpercentile(ref,10),(ref<-2).mean(), np.isfinite(ref).sum()))
for k in [1.0,1.5,2.0,2.5,3.0,4.0]:
    Wk=edit_qvel(k); s=precontact_sum(tg['obs'],T_tg,Wk); s1=precontact_sum(tg['obs'],T_tg,Wk,comp=9)
    str_=' '.join(f'{v:5.1f}' for v in s)
    print(f'k={k}: target mean {np.nanmean(s):5.2f} median {np.nanmedian(s):5.2f} | per-ep: {str_} | robot1 j1 mean {np.nanmean(s1):5.2f}')
print('target seeds             ', ' '.join(f'{v:5d}' for v in seeds_tg))
print('pre-contact window length', ' '.join(f'{(contact_step(tg["obs"],j,T_tg)-int(T_tg.close0[j])-6) if contact_step(tg["obs"],j,T_tg)>0 else -1:5d}' for j in range(20)))
reft=precontact_sum(tr['obs'],T_tr,W,comp=9); print('train robot1 j1 ref mean %.2f'%np.nanmean(reft))
# training with k=3: does the lift still start at contact? cumulative joint1 from contact to contact+6
def postcontact_sum(obs,T,Wk,comp=1):
    out=[]
    for e in range(obs.shape[0]):
        ct=contact_step(obs,e,T)
        if ct<0 or ct+6>499: out.append(np.nan); continue
        out.append(act(Wk,obs[e][ct:ct+6])[:,comp].sum())
    return np.array(out)
for k in [1.0,2.0,3.0]:
    print(f'post-contact (6 steps) joint1 sum: train k={k}: {np.nanmean(postcontact_sum(tr["obs"],T_tr,edit_qvel(k))):.2f}; target: {np.nanmean(postcontact_sum(tg["obs"],T_tg,edit_qvel(k))):.2f}')
```