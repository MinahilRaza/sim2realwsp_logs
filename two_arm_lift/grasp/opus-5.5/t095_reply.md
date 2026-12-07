HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the trained arm schedule lifts before robot0's fingers have closed. Anticipation is needed in two kinds of state: fast final descents, where it should scale with speed, and dwells with the grip site already at handle height, where the lift will start before the slow fingers finish.

The velocity gate (C1, unit 238 alone) does what it was built for: training-trajectory high closes fall from best_3's 12% to 7% (hover 8%, the same as the original). But it leaves 32% late. The remaining late episodes are those where the grip site arrives slowly, dwells at the handle, and the trained schedule then lifts. No speed signal can anticipate those. A crude cost model favours C1 slightly but barely beats the original. It uses P(fail | high) ≈ 0.7 from the real data and about 0.1 per late episode, inferred from roughly 9% env-caused failures at 84% late. Closing early in a dwell at handle height is safe, because the fingers are already around the bar. Only the 2 cm plateau is dangerous. The missing piece is therefore a unit that is high when the grip site is at handle height with the gripper open, and near its hold value on the plateau. I will rank units by response at bottom-open states (|hz| < 0.6 cm, d0 < 3 cm, open) relative to hold, plateau, far reach and lift. If such a unit exists, combining it with unit 238 would cover both the dwell and the fast-descent cases without firing on plateaus.

```python
bottom = (gap_all>0.06)&(d0_all<0.03)&(np.abs(Xall[:,15])<0.006)&(tt<np.where(on_all>0,on_all,500))&(tt>3)
print('n bottom', bottom.sum(), 'episodes with bottom states', len(np.unique(ee[bottom])))
med = lambda m: np.median(H1tr[m],0)
mb, mp, mh, mfr, mfa, ml = med(bottom), med(plat), med(holdm), med(far), med(fast), med(liftm)
sd = H1tr[bottom|plat].std(0)+1e-3
den = mb-mh
rp, rfr, rfa, rl = (mp-mh)/den, (mfr-mh)/den, (mfa-mh)/den, (ml-mh)/den
dsep = (mb-mp)/np.sqrt(0.5*(H1tr[bottom].var(0)+H1tr[plat].var(0))+1e-6)
ok_ = (np.abs(den)>0.6)&(np.abs(rp)<0.35)
cand = np.where(ok_)[0]; cand = cand[np.argsort(-np.abs(dsep[cand]))]
print('unit | bottom | plateau | hold | far | fast | lift | r_plat | r_far | r_fast | r_lift | dsep(bottom-plat) | corr yaw(near) | W2[7,u]')
for u in cand[:15]:
    print(u, mb[u].round(2), mp[u].round(2), mh[u].round(2), mfr[u].round(2), mfa[u].round(2), ml[u].round(2), rp[u].round(2), rfr[u].round(2), rfa[u].round(2), rl[u].round(2), dsep[u].round(2), c_yw[u].round(2), W_orig['W2'][7,u].round(3))
print('for reference 202:', [x[202].round(2) for x in [mb,mp,mh,mfr,mfa,ml]], ' 31:', [x[31].round(2) for x in [mb,mp,mh,mfr,mfa,ml]], ' 238:', [x[238].round(2) for x in [mb,mp,mh,mfr,mfa,ml]])
```