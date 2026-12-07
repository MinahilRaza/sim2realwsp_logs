HYPOTHESIS: The target gripper's integrated command runs about 3x slower, while the policy times its gripper commands for the fast gripper. Its closing→lift behaviour runs on arm cues while the slower fingers are still in transit, so it lifts and carries with open fingers and tips the carton. On release, the long opening dead time makes it let go too late along the -x sweep.

The final candidate (E1 with k=2.3 plus the unit-235 release lead with c=1.25) is saved exactly (max difference 0.0) and backed up to /work/best_2.

The change map looks as intended:
- In the target, arm changes concentrate in closing (0.155), against 0.031 before the close and 0.033 during carry.
- Carry-window gripper flips come from seeds 4 and 17 (intended early opens).
- Post-release flips are toward open (from run 95).
- After release, the edit moves the hand *away* from the carton (target mean -1.64 cm/step; even the 90th percentile is -0.43). The release condition (hand more than 4.2 cm from the carton) is therefore safer, not riskier.

This run writes the full findings, comparisons and decision to notes.md. It also computes summary numbers for the final candidate in both environments: release landings under each gripper model, early-open runs, first-close timing shifts, and closing-phase toggling. These are the numbers I will report. No further edit is planned unless they reveal a regression from the k=2.5 version.

```python
n_t,inn_t,sp_t,dcl_t=release_eval(WC,'TARGET'); n_r,inn_r,sp_r,dcl_r=release_eval(WC,'TRAIN')
zN=[z7_of(WC,tg['obs'][e][first_close(tg,e)+2:first_close(tg,e)+6]) for e in range(20) if first_close(tg,e)>0]
print(f"FINAL target: landed {inn_t}/{n_t}, early-open runs {sp_t}, close shift mean {dcl_t.mean():+.1f} (#delayed {np.sum(dcl_t>0)}) | closing z7<0 steps {sum((b<0).sum() for b in zN)} (orig 4)")
print(f"FINAL train : landed {inn_r}/{n_r}, early-open runs {sp_r}, close shift mean {dcl_r.mean():+.1f} (#delayed {np.sum(dcl_r>0)})")
with open('/work/notes.md','a') as f:
    f.write(f"""
## Runs 82-112 summary (FINAL CANDIDATE saved, copy in /work/best_2)
- Release: target delay open-cmd->fingers move 16-22 steps vs train 4-7. Integrator model (sign-integrated cmd; train s~0.07, target s~0.045) fits delays within 1-1.5 steps and reproduces recorded target outcomes (6/8 carries land inside; seeds 4,17 out).
- Seeds 4,17: open decision lingers (z7 +0.5..+1.7 across the compartment) -> open at x~-0.05, 17-step dead time sweeps the carton to x~-0.15.
- R235 gate (W2[7,235]-=c, b2[7]-=0.99c; unit 235 = progress toward target bin): c=1.25 -> target 8/8 land in (s4,s17 ~x-0.03); no early landings with saturated-integrator check (D=14-18) on 75 train trajectories; train-env 74/75.
  ALTERNATIVE uniform b2[7] shift -0.5/-1.0: target still 6/8, delays first close in 19-20/20 target eps by 7-12 steps -> rejected.
- Closing: matched seeds (0,1,3,4,5,13,17,18) identical until first close; divergence purely from slower fingers. Layer-0 closing->lift switch units fire at steps 9-12 in failures 0,18 with gap still 6.4-5.7 cm.
  E1 (finger-velocity input gain k) lowers lift-mode score (seed 0: 0.8-1.0 -> 0.3-0.5), reduces carry/lift drive (dy -0.91, dz -0.64 cm/step at k=2.3) during closing; train after-contact lift unchanged.
  Side effect: marginal close-cmd toggling at steps 2-5 (neg steps 4 -> 9). Switch-only rescale (S8/S12) removes toggling but loses most arm effect; per-unit attribution diffuse -> rejected.
  ALTERNATIVE close lead (uniform +delta on z7): delta 0.5 -> 8/20 onsets >25 steps early (up to 27 cm from carton) -> rejected; no clean single-unit close gate (run 102).
  Velocity-loop pre-closing hypothesis refuted (run 100). Gap-based switch rejected (contact gap 3.1-6.3 cm depends on grip orientation).
- FINAL: E1 k=2.3 (measured closing-rate ratio 0.55/0.24) + R235 c=1.25. Target landed {inn_t}/{n_t}; train landed {inn_r}/{n_r}. Post-release change moves hand away from carton (target -1.64 cm/step).
""")
print(open('/work/notes.md').read()[-600:])
```