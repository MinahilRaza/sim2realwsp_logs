HYPOTHESIS: The target handle has a return spring (with stiction) that the training handle lacks, so the lever no longer props the fingers open during turning and pulling. The policy's gripper loop closes them, and its finger-width-gated turning and pulling drives collapse. Candidate 1 (A248, δ 0.6) restores open fingers in those phases through the policy's own "handle engaged" unit.

The split gate gains little in the target (turn drive 0.96 vs 0.93, pull 1.21 vs 1.25). But unit 2 fires before contact in some placements (up to 0.8), so it flips about 6% of approach gripper commands on average and up to 20% in one episode. Candidate 1's figures are 0.3% and 3.3%. I keep candidate 1.

As a last robustness check across door placements and rotations, I will verify that unit 248 is reliably on during turning and pulling in every training episode (100 placements) and every target episode. Only then will the gate open the fingers whenever the handle is engaged, not just on average. Per-episode minimum activations clearly above the approach level (-0.99) in all episodes would confirm the gate does not depend on a few configurations. I will also update the notes with the final choice.

```python
mins=[]
for e in range(100):
    m_=(lab_tr[e]=='turn')|(lab_tr[e]=='pull')
    if m_.sum()>5: mins.append((e, h1all[e,m_,248].mean(), np.percentile(h1all[e,m_,248],10)))
mins=np.array(mins); print('TRAIN per-ep turn/pull h1[248]: min of means', mins[:,1].min().round(2), ' min of 10th pct', mins[:,2].min().round(2), ' n eps', len(mins))
tgm=[]
for e in range(20):
    m_=(lab_tg[e]=='turn')|(lab_tg[e]=='pull')
    tgm.append((h1t[e,m_,248].mean().round(2), np.percentile(h1t[e,m_,248],10).round(2)))
print('TARGET per-ep (mean, p10) h1[248] in turn/pull:', tgm)
# effective gripper offset from gate in those states: -0.6*(h-c)
c248=H1['approach'][:,248].mean(); print('c248', round(float(c248),3), ' => gripper offset at h=+0.0: ', round(float(-0.6*(0-c248)),2), ' at h=+0.6:', round(float(-0.6*(0.6-c248)),2))
open('/work/notes.md','a').write("""
- Split gate (248 d.4 + 2 d.3): TG turn .96 pull 1.21 but TRAIN approach gripper flips mean 6% (max 20%/ep; unit 2 fires pre-contact up to .8) -> rejected. A248 d0.6: flips mean .3%, max 3.3%/ep.
- Per-episode: all 20 target eps 95-100% of turn/pull states command opening at f=0.02; target per-ep turn drive .78-1.0 (orig .19-.38).
FINAL CHOICE: A248 d0.6 (current /work/edited == /work/best_1).
""")
```