HYPOTHESIS: The target's contact-phase observation pattern is shifted (fingers z=-1.34, handle-to-eef z, joint velocities z about -1). However, door_pos[2] also appears with z=-1.26 although its raw mean difference is 0.0000. That suggests a near-constant input with a tiny variance, whose normalised value is hypersensitive to the target's more rigid door.

Substituting finger positions plus handle-to-eef plus joint velocities brings the target turn push strength back to about the training level (clipped 1.02 vs 1.00). The same substitution changes training reach actions by 0.26-0.36 on average, so a constant substitution is too blunt for an edit. The unexpected finding is dim 2 (door_pos z): a raw mean difference of -0.0000 produces z=-1.26. That can only happen if its normalisation variance is tiny, so its normalised value moves a lot for micro-scale changes such as the door tilting slightly when the handle is pushed. I'll inspect the normalisation constants (smallest variances), how far x moves in training versus target turn steps for those dims, and how strongly the first layer weights them. If such a dimension carries a large share of the turn-push difference, the cause is a micro-scale door-state reading that the rigid target door no longer produces, and the fix is a small, specific input-weight edit.

```python
import numpy as np, pandas as pd
ov = np.asarray(NORM['obs_var']) if isinstance(NORM,dict) else None
om = np.asarray(NORM['obs_mean']); eps = NORM['epsilon']; clipo = NORM['clip_obs']
print('eps',eps,'clip',clipo)
W0 = load_original('W0')
sd_ = np.sqrt(ov+eps)
order = np.argsort(sd_)[:14]
X_tr = normalize(O_tr.reshape(-1,64)).reshape(O_tr.shape); X_tg = normalize(O_tg.reshape(-1,64)).reshape(O_tg.shape)
rows=[]
for i in order:
    rows.append(dict(dim=i,name=nm[i],sd=sd_[i],W0colnorm=np.linalg.norm(W0[:,i]),
        xTR_turn=X_tr[...,i][Mtr['turn']].mean(), xTG_turn=X_tg[...,i][Mtg['turn']].mean(),
        xTR_reach=X_tr[...,i][Mtr['reach']].mean(), xTG_reach=X_tg[...,i][Mtg['reach']].mean(),
        xTR_pull=X_tr[...,i][Mtr['pull']].mean(), xTG_pull=X_tg[...,i][Mtg['pull']].mean(),
        stdTR_turn=X_tr[...,i][Mtr['turn']].std(), stdTG_turn=X_tg[...,i][Mtg['turn']].std()))
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
print(pd.DataFrame(rows).round(3).to_string())
# raw door_pos[2] distribution
for tag,O,M in [('TR',O_tr,Mtr),('TG',O_tg,Mtg)]:
    v=O[...,2]; print(tag,'door_pos[2] raw: min/max',v.min().round(7),v.max().round(7),'turn mean',v[M['turn']].mean().round(7),'reach mean',v[M['reach']].mean().round(7))
```