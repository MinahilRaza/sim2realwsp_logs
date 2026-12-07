HYPOTHESIS: The main cause is a carton about 3.8 cm shorter: the anticipatory close fires at the training hand height, so the fingers pinch the gable top. Some target failures also involve an off-centre grasp that the policy then abandons, which may be partly independent of the environment change.

Seed 4 shows the second failure mode. After the reopen, the hand grasped low at the right width. However, the carton sat 3.5 cm off-centre along gripper x (relx −0.035, against −0.01 in seed 6). The policy then kept pushing down (intended dz about −40 mm) instead of lifting, and opened, so this is its learned "bad grasp, retry" response. A height gate removes the gable pinch but cannot help this. I first need to know how many of the 10 target failures are caused by the environment change and how many would fail in training too. I will tabulate, per target failure seed:
- the training outcome for the same seed,
- the first-clamp s and finger width,
- relx at the clamp,
- the number of grasp onsets,
- the final carton height, to flag tipped cartons.

I will compare relx at clamp with the training distribution. This will bound the gain a close-timing fix can deliver.

```python
trs = tr['success']; 
def ep_summary(ob, ph, succ, e, tcl):
    fw_ = ob[:, ig0]-ob[:, ig0+1]; g = ph[:,1]
    onsets = int(((g[1:]) & (~g[:-1])).sum() + g[0])
    relx = ob[tcl+1, O['milk_to_eef_pos'].start] if tcl>=0 else np.nan
    s_cl = ob[tcl, iez] - (2*ob[tcl, imz]-0.80) if tcl>=0 else np.nan
    return dict(onsets=onsets, s_cl=round(s_cl,3), relx_cl=round(relx,3), mz_end=round(ob[-1,imz],3), my_end=round(ob[-1,imz-1],3), maxlift=round(ob[:,imz].max()-ob[0,imz],3))
rows_=[]
for e in range(20):
    sd_=int(tg['seed'][e]); tcl=int(cltg.tclamp[e])
    d_ = ep_summary(otg[e], tg['phases'][e], tg['success'][e], e, tcl)
    d_.update(seed=sd_, tg_succ=bool(tg['success'][e]), tr_succ=bool(trs[sd_]))
    rows_.append(d_)
dfT = pd.DataFrame(rows_)[['seed','tg_succ','tr_succ','onsets','s_cl','relx_cl','maxlift','mz_end','my_end']]
print(dfT.to_string())
rx_tr = np.array([otr[e, int(cltr.tclamp[e])+1, O['milk_to_eef_pos'].start] for e in range(100) if cltr.tclamp[e]>=0])
print('train relx at clamp: pcts 5/25/50/75/95', np.percentile(rx_tr,[5,25,50,75,95]).round(3))
ons_tr = [ep_summary(otr[e], tr['phases'][e], trs[e], e, int(cltr.tclamp[e]))['onsets'] for e in range(100)]
print('train grasp onsets dist', np.bincount(ons_tr))
```