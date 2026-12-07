HYPOTHESIS: The target handle has a strong return spring, so it needs a sustained, training-level push to turn and hold, and then a training-level pull. The policy's engagement coordinate sits about 20% low in the target (about 11 against 14.2), so its push collapses to about 30% of normal and to near zero in the stuck states.

The averaged-direction edit with γ=0.08 meets the rule I set before looking: bring the stalled episodes' clipped turn strength to the training value. That strength goes from 0.298 to 0.933 (training 1.0). The target pull-phase strength rises from 0.35 to 1.02 (training 1.11), and the fraction of pull-phase steps below 0.4 falls from 57% to 4.6% (training 0%). The stuck states of episodes 0 and 7 move from about zero to a turn push of 0.57 and a pull of 0.67. The cost on training data stays small: reach |Δa| 0.031, turn cosine 0.895 and pull cosine 0.927 relative to the original actions. The turn-only direction at γ=0.08 gives a lower pull strength (0.82) and a bigger fraction of weak pull steps (12%), so the averaged direction is better. I'll save this edit (replacing the provisional one) and run a robustness check on all 100 training episodes (per-episode reach-phase change and action saturation) and on the 20 target episodes (per-episode turn and pull strength), and record the notes and a backup copy.

```python
import numpy as np, pandas as pd, shutil
u_fin = norm_u(u_avg); gamma_fin = 0.08
W2f,b2f = make_edit_u(gamma_fin,u_fin)
save_edit('W2', W2f.astype(np.float32)); save_edit('b2', b2f.astype(np.float32))
shutil.copytree('/work/edited','/work/best_2',dirs_exist_ok=True)
Wn = current_weights()
print('edited tensors:', edited(), ' W2 diff norm', np.linalg.norm(Wn['W2']-W2o).round(3), ' rank of diff', np.linalg.matrix_rank(Wn['W2']-W2o, tol=1e-6))
# robustness: per-episode checks using the saved weights
o_tr_f = policy_forward(Wn, O_tr.reshape(-1,64))[-1].reshape(100,500,8); o_tg_f = policy_forward(Wn, O_tg.reshape(-1,64))[-1].reshape(20,500,8)
aF_tr=np.clip(o_tr_f[...,:7],-1,1); a0_tr=np.clip(out_of(W2o,b2o,O_tr)[...,:7],-1,1)
aF_tg=np.clip(o_tg_f[...,:7],-1,1); a0_tg=np.clip(o_tg_orig[...,:7],-1,1)
print('gripper output unchanged:', np.abs(o_tr_f[...,7]-out_of(W2o,b2o,O_tr)[...,7]).max())
rd=np.array([np.abs(aF_tr[e]-a0_tr[e])[Mtr['reach'][e]].mean() for e in range(100) if Mtr['reach'][e].any()])
print('TR per-episode reach-phase mean|dA|: mean %.3f  p90 %.3f  max %.3f'%(rd.mean(),np.percentile(rd,90),rd.max()))
sat0=(np.abs(a0_tr)>0.999).mean(); sat1=(np.abs(aF_tr)>0.999).mean(); print('TR fraction of saturated arm-action entries: orig %.3f edit %.3f'%(sat0,sat1))
for nm_,M in [('reach',Mtr['reach']),('turn',Mtr['turn']),('pull',Mtr['pull'])]:
    print('TR',nm_,'mean|dA| %.3f'%np.abs(aF_tr-a0_tr)[M].mean(), ' cos %.3f'%cosv(aF_tr[M],a0_tr[M]).mean())
# TG per-episode turn and pull strength after edit
rows=[]
for e in range(20):
    mt_=Mtg['turn'][e]; mp_=Mtg['pull'][e]&(O_tg[e,:,6]<0.3)
    rows.append(dict(ep=e,succ=int(tg['success'][e]), Sturn_orig=(a0_tg[e]@rn)[mt_].mean() if mt_.any() else np.nan, Sturn_new=(aF_tg[e]@rn)[mt_].mean() if mt_.any() else np.nan,
                     Spull_orig=(a0_tg[e]@pull_n)[mp_].mean() if mp_.any() else np.nan, Spull_new=(aF_tg[e]@pull_n)[mp_].mean() if mp_.any() else np.nan,
                     reach_dA=np.abs(aF_tg[e]-a0_tg[e])[Mtg['reach'][e]].mean() if Mtg['reach'][e].any() else np.nan))
print(pd.DataFrame(rows).round(2).T.to_string())
# early-trajectory check: matched first 17 steps (before contact) in TG: how much do actions change before any contact?
pre=[np.abs(aF_tg[e,:t0_]-a0_tg[e,:t0_]).mean() for e,t0_ in enumerate(dfi['t0'].values)]
print('TG pre-contact (approach) mean|dA| per ep: mean %.3f max %.3f'%(np.mean(pre),np.max(pre)))
with open('/work/notes.md','a') as f_:
    f_.write("""
## Diagnosis update (runs 22-38)
- Matched episodes diverge at first touch (t0=17..61): handle_qpos moves 0.01-0.03/step in TR but ~5e-5/step in TG; door hinge exactly 0 in TG (wobbles 1e-3 in TR). Target handle has a strong return spring: weak push (S<0.35) -> handle retracts -0.005..-0.008/step (TR: ~0); strong push (S>0.5) turns it at 0.008-0.012/step (TR 0.010-0.016). So the handle is NOT impossibly stiff; the policy under-pushes.
- Push strength S = clipped arm action . ref_turn/|ref_turn|^2 (ref_turn = TR mean turn action). TG failures (17 eps): S 0.07-0.27, eef 4-4.8cm from handle; successes/near-misses S 0.63-0.72, 2.4-3cm. Fingers follow own gripper cmd (R2 .997): not a sensor fault. door_pos[2] suspicion was an artifact (constant).
- Engagement coordinate proj = (h1-h_reach_mean).v_unit, v = mean h1 TR turn - mean h1 TR reach: TR turn 14.2, TG stall eps 10-11.4, TG good eps 13.5-14.3 (corr with S across eps 0.97). Stuck states (ep0/7 after turn) proj 6-9, actions ~0.
- Pull phase TG S_pull 0.35 vs TR 1.11 (57% steps <0.4).
## Edit (best_2): rank-1 engagement-gated amplification of own contact push
- W2[:7] += 0.08 * u (x) v_unit ; b2[:7] -= 0.08*u*(v_unit.hr); u = normalised mean of TR turn and pull reference pushes; gripper row untouched. Delta action = gamma*u*(engagement coordinate), zero-mean in reach.
- Offline: TG stall S_clip 0.30->0.93 (TR 1.0), TG pull S 0.35->1.02 (TR 1.11), frac pull steps<0.4 57%->4.6%. TR reach dA 0.031, turn cos 0.895, pull cos 0.927.
- Alternatives compared (stall S_clip / TR reach dA): global arm gain x2 0.376/0.176, x3 0.403/0.263; unit scaling 3x 0.478/0.092, 5x 0.606/0.181; finger-input substitution S_clip 0.70 / TR reach dA 0.28; rank-1 g0.055 turn dir 0.783/0.019.
""")
print('notes written')
```