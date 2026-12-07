HYPOTHESIS: The target-specific failures come from the weaker fingers: deep jams with finger 1 pinned partly or fully closed (ep5, plus the delays in ep7, ep9 and ep16) and the one-sided grip in hold (ep1). The policy misreads both because it reads aperture from finger 2 alone. The shallow jam (ep14) appears to be a pre-existing policy failure that also occurs with strong fingers.

Training ep11 matches target ep14 almost exactly: fingers fully open (+40/-40), lever stuck at local y ≈ +0.031 beside finger 1, handle pressed down to 0.78 rad (ep14: 0.91), hinge 0.02, lateral push +30..+54 for 400 steps. So the shallow jam happens with strong fingers too and is not caused by the target gripper. Training ep9 starts as a deep jam (finger 1 pinned at 0 under a -40 x push, like target ep9). A1 turns that into a retreat (-29 lateral, +15 z). Later the training episode stalls in a fully-open shallow jam where A1 is neutral. To set a baseline for what A1 can and cannot fix, I will classify all failed training episodes (out of 100) and the failed target episodes by stall type. The stall type is defined by finger openings, handle angle and lateral handle position during the stall. If most training failures are fully-open shallow jams, the expected ceiling for a gripper-reading fix is roughly the training success rate. A1's target improvement should then come from removing the deep jams and the hold sag.

```python
fails_tr = np.where(~tr['success'].astype(bool))[0]; fails_tg = np.where(~tg['success'].astype(bool))[0]
print('train failures:', list(fails_tr), f'({len(fails_tr)}/100)', '| target failures:', list(fails_tg))
def classify(Ob, e):
    sl = slice(300, 500)
    q1_ = Ob[e, sl, 60].mean(); q2_ = Ob[e, sl, 61].mean()
    ly = np.mean([to_local(Ob, e, t)[0][1] for t in range(300, 500, 20)])
    d_ = np.linalg.norm(Ob[e, sl, h2e], axis=1).mean()
    hmax = Ob[e, :, 13].max(); gmax = Ob[e, :, 6].max()
    # deep-jam time: steps with q1<0.025 while q2<-0.03 and d<5cm in first 300 steps
    deep = int(((Ob[e, :300, 60] < 0.025) & (Ob[e, :300, 61] < -0.03) & (np.linalg.norm(Ob[e, :300, h2e], axis=1) < 0.05)).sum())
    kind = 'opened-sagged' if gmax > 0.25 else ('shallow(fully-open,lever beside f1)' if q1_ > 0.035 and ly > 0.02 else ('deep(f1 pinned)' if q1_ < 0.03 else 'other'))
    return dict(ep=e, q1=round(1000*q1_,1), q2=round(1000*q2_,1), loc_y=round(ly,3), d_cm=round(100*d_,1), handle_max=round(hmax,2), hinge_max=round(gmax,3), deep_steps_t<300=deep, kind=kind) if False else (e, round(1000*q1_,1), round(1000*q2_,1), round(ly,3), round(100*d_,1), round(hmax,2), round(gmax,3), deep, kind)
cols = ['ep','q1mm','q2mm','loc_y','d_cm','handle_max','hinge_max','deep_steps<300','kind']
print('TRAIN failures'); print(pd.DataFrame([classify(Otr, e) for e in fails_tr], columns=cols).to_string(index=False))
print('TARGET failures'); print(pd.DataFrame([classify(Otg, e) for e in fails_tg], columns=cols).to_string(index=False))
deep_tr = [classify(Otr, e)[7] for e in range(100)]; deep_tg = [classify(Otg, e)[7] for e in range(20)]
print('episodes with >=20 deep-jam steps: train %d/100, target %d/20' % (sum(np.array(deep_tr) >= 20), sum(np.array(deep_tg) >= 20)))
```