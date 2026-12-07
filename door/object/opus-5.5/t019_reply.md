HYPOTHESIS: Lower friction at the gripper–handle contact in the target lets the lever slide out of the fingers while the policy turns it and starts pulling. Its moderate squeeze (a7 ≈ 0, versus fingers blocked at ~3 cm each in training) no longer holds the lever, so the handle stalls near 1 rad and the door can't be pulled.

The lever-frame view shows the slip directly. In the target the eef drifts radially past the lever tip (14.4 vs 12.7 cm at 0.9 rad) and axially away from the door (3.7 vs 1.1 cm). Meanwhile the fingers close to their free-space set point (~1.3 cm each vs 3.0–3.5 cm in training), so the lever is no longer between them. The two target successes had much higher mean gripper commands (a7 0.60 and 0.25 vs ~0.05 in failures), which hints that a stronger squeeze compensates the lower friction. I'll now compare, per target episode, the phase-specific gripper command (approach and turning phases), finger opening and lever-frame drift against success. That tests whether squeeze strength separates holding from slipping in the target. A clear relation (higher a7 → fingers stay blocked open → no axial drift) supports a gripper-strength fix; no relation means the arm motion (pulling too early) is the main lever to edit.

```python
rows=[]
for name,O,A,S in [('tr',O_tr[:20],A_tr[:20],tr['success'][:20]),('tg',O_tg,A_tg,tg['success'])]:
    for e in range(20):
        r_=eef_in_lever(O,e); L=r_[0]
        hq=O[e,:,13]
        t1=first[e]; t03=np.argmax(hq>0.3) if (hq>0.3).any() else 499; t09=np.argmax(hq>0.9) if (hq>0.9).any() else 499
        rows.append(dict(env=name,e=e,succ=int(S[e]),a7_appr=A[e,t1:t03,7].mean().round(2),a7_turn=A[e,t03:t09,7].mean().round(2),
                         fing_turn=O[e,t03:t09,60].mean().round(4),ax_turn=(L[t03:t09,2].mean()*100).round(2),rad_turn=(L[t03:t09,0].mean()*100).round(2),t03=t03,t09=t09))
df=pd.DataFrame(rows); print(df.to_string())
```