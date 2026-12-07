HYPOTHESIS: The target handle has a return spring (with stiction) that the training handle lacks, so the lever no longer props the fingers open during turning and pulling. The policy's gripper loop closes them, and its finger-width-gated turning and pulling drives collapse. Candidate 1 (A248, δ 0.6) restores open fingers in those phases through the policy's own "handle engaged" unit.

In all 20 target episodes unit 248 is clearly on during turning and pulling, with per-episode means of 0.65-0.91. But at least one training episode has a mean of -0.97 in those phases, so the gate apparently stays off there. If that happens for some door placements, the fix would not fire in some unseen target episodes.

I will list training episodes whose unit-248 mean during turn/pull is low and look at their situation: handle angle, hinge, distance and finger state. That tells me whether they are odd phase labels (e.g. the handle pushed to a negative angle, or a stuck failure episode) or genuine turning in a placement the gate misses. Odd states would leave the gate robust; genuine misses would call for broadening it, e.g. a second gate unit active in those placements.

```python
lowe=[(int(e),round(m,2)) for e,m,p in mins if m<0.3]
print('train eps with mean h1[248]<0.3 in turn/pull:', lowe)
for e,_ in lowe[:5]:
    m_=(lab_tr[e]=='turn')|(lab_tr[e]=='pull')
    ts=np.where(m_)[0]
    print(f' ep{e} success={tr["success"][e]} n={m_.sum()} t range {ts.min()}-{ts.max()} hq {otr[e,ts,hq][:,0].min():.2f}..{otr[e,ts,hq][:,0].max():.2f} hinge max {otr[e,ts,hg][:,0].max():.2f} dist med {np.median(np.linalg.norm(otr[e,ts][:,S("handle_to_eef_pos")],axis=-1)):.3f} h1[248] med {np.median(h1all[e,ts,248]):.2f}')
# fraction of all train turn/pull states with h1[248]<0
m_all=(lab_tr=='turn')|(lab_tr=='pull'); print('frac train turn/pull states with h1[248]<0:', (h1all[m_all][:,248]<0).mean().round(3), ' target:', (h1t[(lab_tg=="turn")|(lab_tg=="pull")][:,248]<0).mean().round(3))
```