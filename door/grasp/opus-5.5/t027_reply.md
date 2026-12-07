HYPOTHESIS: The target gripper's fingers are weak (force-limited, about 0.05 m/s). The policy gauges how open the gripper is, and so how far to push the hand toward the handle, from finger 2 alone. When the weak door-side finger 1 is blocked, the policy still reads "open" and pins it against the lever.

Rewriting the finger-2 input globally as a mix of both fingers leaves symmetric approach states unchanged, as designed (approach |Δa| 0.005–0.010 in training). It does change turning, pulling and holding, where the fingers are asymmetric in the other direction: finger 1 is pushed more open than finger 2. Training pull-phase gripper-sign agreement drops to 0.73–0.82, and hold-phase arm actions change by 0.06–0.09. So a global substitution is too blunt. The asymmetry has opposite signs in the two cases: q1 < -q2 in a jam and q1 > -q2 when the handle is held. The right physical quantity is the least-open finger, min(q1, -q2), which equals the finger-2 reading whenever the handle is held. A min can't be built at the input layer, so I'll first attribute the finger-2 input's effect to individual layer-0 units. For each unit I'll ask how much substituting finger 1 for finger 2 in that unit alone changes (a) the push in jam states and (b) actions in the turn, pull and hold phases. If a compact set of units carries the jam push while being nearly inert in the later phases, a unit-restricted substitution can approximate the min.

```python
Wor = {k:np.asarray(load_original(k)) for k in NAMES}
s1 = np.sqrt(NORM['obs_var'][60]+NORM['epsilon']); s2=np.sqrt(NORM['obs_var'][61]+NORM['epsilon'])
m1 = NORM['obs_mean'][60]; m2=NORM['obs_mean'][61]
def subst_weights(units, alpha, base=None):
    Wd = {k:v.copy() for k,v in (base or Wor).items()}
    u = np.asarray(units)
    w61 = Wd['W0'][u,61].copy()
    Wd['W0'][u,61] = (1-alpha)*w61
    Wd['W0'][u,60] = Wd['W0'][u,60] - alpha*(s1/s2)*w61
    Wd['b0'][u] = Wd['b0'][u] - alpha*(m1+m2)/s2*w61
    return Wd
# verify equivalence with obs-level substitution for all units
Wall = subst_weights(np.arange(256),1.0)
Xchk = Ot.reshape(-1,64)[::7]
print('equivalence check max diff', np.abs(act(Xchk,Wall)-act(obs_alpha(Xchk,1.0),Wor)).max())
rng=np.random.default_rng(0)
other_tr = O.reshape(-1,64)[(ph_tr.reshape(-1)>0)]; other_tr = other_tr[rng.choice(len(other_tr),3000,replace=False)]
other_tg = Ot.reshape(-1,64)[(ph_tg.reshape(-1)>0)]; other_tg = other_tg[rng.choice(len(other_tg),1500,replace=False)]
a_jam0 = act(jam_states,Wor); push0 = cmd_local_batch(jam_states,a_jam0)[:,1].mean()
a_otr0 = act(other_tr,Wor); a_otg0=act(other_tg,Wor)
rows=[]
for j in range(256):
    Wd=subst_weights([j],1.0)
    pj = cmd_local_batch(jam_states,act(jam_states,Wd))[:,1].mean()-push0
    dtr = np.abs(act(other_tr,Wd)[:,:7]-a_otr0[:,:7]).mean()
    dtg = np.abs(act(other_tg,Wd)[:,:7]-a_otg0[:,:7]).mean()
    rows.append((j,pj,dtr,dtg,Wor['W0'][j,61]))
ua = pd.DataFrame(rows,columns=['unit','dpush_jam','dother_tr','dother_tg','w61'])
print('sum of single-unit dpush', ua.dpush_jam.sum().round(1), ' all-unit dpush', (cmd_local_batch(jam_states,act(jam_states,Wall))[:,1].mean()-push0).round(1))
print(ua.sort_values('dpush_jam').head(25).round(4).to_string())
```