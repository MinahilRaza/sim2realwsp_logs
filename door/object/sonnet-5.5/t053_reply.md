HYPOTHESIS: In the target the policy reads a shifted contact pattern (fingers not opening, eef 2 cm off in z, lower joint velocities). It therefore activates its "engaged push" hidden pattern only about 30% as strongly, and the target handle's spring-back then wins.

I withdraw the door_pos[2] suspicion. It is constant at 1.1 in both environments, and its normalised value is identical (x about -0.001 everywhere); the z-score was an artifact of a tiny standard deviation. The real, shared shifts are gripper_qpos[0] (normalised -0.51 in the target vs +0.84 in training during the turn), handle_to_eef z (1.34 vs 0.13) and the joint velocities. Fingers follow the policy's own gripper command, so they are not a sensor fault, and a recalibration of the finger readings would have no physical justification. Because the deficit sits in a hidden "engagement" pattern, a better edit is an output-side one. I'll build a contrast direction in layer-1 space (mean turn pattern minus mean reach pattern from training data only, no optimisation) and measure how strongly the target's turn and stall states project onto it versus training turn, reach and pull states. If the target states project clearly above reach and the projection is not tiny, I can amplify the policy's own push along that direction: a rank-1 update to W2 centred on the reach mean, so reach actions are unchanged.

```python
import numpy as np, pandas as pd
W2o = load_original('W2'); b2o = load_original('b2')
Hf_tr = H1_tr; Hf_tg = H1_tg
hr = Hf_tr[Mtr['reach']].mean(0)            # reach-phase mean pattern (training only)
ht = Hf_tr[Mtr['turn']].mean(0)
v = ht - hr; vn = np.linalg.norm(v); v_unit = v/vn
def proj(H,M): 
    s=(H[M]-hr)@v_unit; return s.mean(), s.std()
print('v norm', vn.round(3))
for k in ['reach','turn','pull']:
    print(k, 'TR (mean,std)', np.round(proj(Hf_tr,Mtr[k]),3), ' TG', np.round(proj(Hf_tg,Mtg[k]),3))
# per target episode: projection on stalled-turn steps vs successful episodes, and vs push strength S
q_tg=np.abs(O_tg[...,13]); d_tg=np.linalg.norm(O_tg[...,10:13],axis=-1)
sp_tg=(Hf_tg-hr)@v_unit
rows=[]
for e in range(20):
    m=Mtg['turn'][e]
    rows.append(dict(ep=e,succ=int(tg['success'][e]),proj_turn=sp_tg[e][m].mean() if m.any() else np.nan,S_turn=S_tg[e][m].mean() if m.any() else np.nan,
                     proj_reach=sp_tg[e][Mtg['reach'][e]].mean() if Mtg['reach'][e].any() else np.nan))
dfp=pd.DataFrame(rows).round(2); print(dfp.T.to_string())
print('corr(proj_turn,S_turn) across TG eps', np.corrcoef(dfp.proj_turn.fillna(0),dfp.S_turn.fillna(0))[0,1].round(2))
# step-level correlation within TG turn steps between projection and pre-clip strength
Spre_tg = (policy_forward(W,O_tg.reshape(-1,64))[-1][:,:7]@rn).reshape(20,500)
print('step corr proj vs S_pre within TG turn:', np.corrcoef(sp_tg[Mtg['turn']],Spre_tg[Mtg['turn']])[0,1].round(3),
      ' TR:', np.corrcoef(((Hf_tr-hr)@v_unit)[Mtr['turn']], (policy_forward(W,O_tr.reshape(-1,64))[-1][:,:7]@rn).reshape(100,500)[Mtr['turn']])[0,1].round(3))
```