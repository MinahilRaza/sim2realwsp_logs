HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold; a residual weak bin (robot1, yaw ≥ 40°) comes from the wider body under its outer finger.

The third component is refuted. A size-gated shift of robot1's perceived handle leaves training exactly unchanged, as designed, but the steep-yaw bin only moves from 0.06 to 0.12-0.19 clean, while other bins drop (for the radial direction, overall both-clean falls from 0.65 to 0.49-0.65, and r1 at yaw −40..−20 falls from 0.69 to 0.31-0.50). Only world +x at 15 mm is marginally higher (0.67 vs 0.65), which is noise and has no physical rationale, so I will not use it. I conclude that robot1's steep-yaw landing point is not servoed on the perceived handle within the 13-16 steps before touchdown, so input re-reading cannot fix it; I keep A+B (`best_2`) as the submission. Now I will write the missing runs into the notes, and pull up the sources of the pot-size variation tools I built earlier (`pot_variant`, `prop_variant`, `raise_system`, `hold_report`) so I can check how the edit behaves for pots between and slightly beyond the two sizes.

```python
notes_new = """
## Runs 65-90 (second restart; kernel variables survived)
- /work/edited = /work/best_2 = W_final2 = B + A with gammas r0 3.03, r1 1.41 (G_FINAL). best_1 = same with r1 1.97. Only W2 row 9 / b2[9] differ.
- Re-score (run 84), predictor clean r0/r1/both: TARGET orig .24/.46/.12, B only .23/.43/.09, best_1 .84/.74/.59, best_2 .86/.75/.65, g_final(2.64/1.22) .74/.72/.50.
  TRAIN orig .71/.89/.66, best_1 .75/.90/.66, best_2 .75/.88/.65. best_2 r1: rise 5 mm, touchdown step 22 (best_1: 16 mm, step 27) -> gentler, same result. KEEP best_2.
- Yaw split (run 85, best_2 TARGET, r0/r1): [-60,-40) .94/1.00, [-40,-20) .75/.69, [-20,0) .89/1.00, [0,20) .86/1.00, [20,40) .72/.72, [40,60) 1.00/.06.
  r0 unclean cases are near misses (sd median +1.2 mm). r1 weak bin = yaw>=40 (15 of 25 unclean): touches at step ~16, delay inactive there (early drive 3.1 > gamma).
- Geometry of weak bin (run 87): train r1 at yaw>=40 straddles side bar, tips (23,116) inside loop and (80,65) BESIDE body (half-width 70). Target: outer tip (80,69) is ON body (84).
- Real target evidence (run 88): seed 4 (yaw 50) grasp1 at step 269 (fail, r0 never grasps), seed 30 (yaw 47.5) grasp1 at 151 (success). So weak bin = slow recovery, not hard stall.
- Third component REFUTED (run 90): size-gated (same s(x) as B) fixed-direction shift of perceived handle1 (10-25 mm): train identical, steep bin only .06 -> .12-.19,
  other bins drop (both-clean .65 -> .49-.65). Yaw-dependent size-gated shift is bilinear -> not expressible in W0. DROPPED.
- B recap: x' = x + s(x)*S, s = (mean handle z - pot z - 0.06)/0.014 (0 train pot, 1 target pot); S lowers pot z 1.4 cm, handle z and gripper z 2.8 cm, joints by DQ_REF.
- Run 80: lone-grasp r1 intended dz: orig +5.6 mm, exact virtual +13.0, B +12.3 -> B matches exact shift.
"""
with open('/work/notes.md', 'a') as f_:
    f_.write(notes_new)
for nme in ['prop_variant', 'pot_variant', 'raise_system', 'target_init_from_train', 'hold_report', 'one_grasp_report']:
    try:
        src_ = _insp.getsource(globals()[nme])
        print(f'===== {nme} ({len(src_)} chars) =====')
        print(src_[:1500])
    except Exception as ex_:
        print(nme, 'no source:', ex_)
```