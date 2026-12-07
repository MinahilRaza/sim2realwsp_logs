HYPOTHESIS: The target carton is shorter (origin rests 6.2 cm above the floor instead of 8.1 cm), and the policy's timed, height-blind closing catches it at or above the top edge, so it pinches the ridge, tips the carton over, or loses it as it pivots out of a too-high grip.

The timelines confirm the failure mechanics. In seed 1 the fingers close 5.6-6.5 cm above the origin down to a gap of under 1 cm, so they pinch the top ridge; the carton is dragged at a 17-20 degree tilt and dropped. In seed 4 the carton is knocked onto its side. In seeds 24 and 15 the grasp forms at 4.4 cm and 5.9 cm and the carton pivots out during the lift. The carton stays upright before contact, with tilt under 0.1 degrees in both environments, so it is not a pose change. A carton lying on its side rests at z = 0.838 in the target, so I want to compare lying height and finger gap during grasp against training to pin down whether the carton is shorter only or also wider. I also want to see, on matched seeds, how the hand trajectory before contact differs between the two environments, meaning whether the policy already reacts to the lower carton height it reads. That would tell me whether an input-level fix could work or whether the close gate is really needed.

```python
# 1) carton geometry clues: lying height, gap during grasp
for name,d in (('train',tr),('target',tg)):
    obs = d['obs']; t = quat_tilt(obs[:,:,10:14]); z = obs[:,:,9]
    lying = (t>88)&(t<92)&(np.abs(obs[:,:,35:42]).sum(-1)>=0)
    gap = obs[:,:,60]-obs[:,:,61]
    g = d['phases'][:,:,1]
    # gap during grasp: use obs at t+1 (phases are after step t)
    gg = gap[:,1:][g[:,:-1]]
    print(name, 'lying steps', int(lying.sum()), 'lying z quantiles', np.round(np.quantile(z[lying],[.05,.5,.95]),4) if lying.sum() else None,
          '| gap in grasp quantiles', np.round(np.quantile(gg,[.05,.25,.5,.75,.95]),4))
# 2) matched seeds: pre-contact trajectories
trseed = list(tr['seed'])
def first_move(d,e):  # first step the carton moves > 2 mm from its settled position
    p = d['obs'][e][:,7:10]; ref = p[5]
    m = np.where(np.linalg.norm(p-ref,axis=1)>0.002)[0]
    return int(m[0]) if len(m) else 500
rows=[]
for e,s in enumerate(seeds):
    et = trseed.index(s)
    ot = tr['obs'][et]; og = tg['obs'][e]
    c_tr, c_tg = first_move(tr,et), first_move(tg,e)
    T = min(c_tr,c_tg)-1
    djoint = np.abs(ot[:T,14:21]-og[:T,14:21]).max()
    # time when joint trajectories first differ by >0.01 rad
    dj = np.abs(ot[:,14:21]-og[:,14:21]).max(1); td = int(np.argmax(dj>0.01))
    rows.append((s, bool(tg['success'][e]), bool(tr['success'][et]), c_tr, c_tg, td, djoint, ot[c_tr-1,51]-ot[c_tr-1,9] if c_tr<500 else np.nan, og[c_tg-1,51]-og[c_tg-1,9] if c_tg<500 else np.nan,
                 ot[min(c_tr,499)-1,51], og[min(c_tg,499)-1,51]))
print(pd.DataFrame(rows, columns=['seed','tg_succ','tr_succ','move_tr','move_tg','t_joint_diverge','max_joint_diff_before','h_tr_at_move','h_tg_at_move','eefz_tr','eefz_tg']).to_string())
```