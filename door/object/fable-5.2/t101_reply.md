HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 100 passed the pre-stated check and saved V10. On the recorded target states, V10 commands motion toward the latch axis in 97-100% of near-handle states (-21 to -34 mm per step along the lever), where the original policy commands -17 to +2. It also commands the gripper open, a lift, and motion toward the door in the states where the original was pressing on the lever tip, which is the policy's own "go over the lever and hook behind it" behaviour, now aimed at the short lever. The saved files equal the in-memory weights exactly, the four untouched tensors are identical to the original, and a copy is in `/work/best_2` (V4 remains in `/work/best_1`).

Before any further analysis I will record all of this in the notes file, since it is what I get back if the conversation restarts: the findings of runs 81-100 with their numbers, the definition of V10, why it replaced V4, and the pitfall with the overwritten `sig` variable. No analysis in this run.

```python
notes_add = r"""

## Runs 81-100 (after 2nd restart): V10 SAVED (/work/edited = /work/best_2 = V10; best_1 = V4 fallback)
- Kernel state survived. PITFALL: global `sig` was overwritten in run 82 -> use SIG_N, MU_N and build_affine(G, L, c, k) (run 91), not build_general.
- Input clipping: only joint_vel/joint_acc/gripper_qvel, 0.05% train / 0.8% target states -> edit (reads door/handle pos, hinge, handle q; writes h2e, d2e, eef, joints, cos, sin) unaffected.
- Finger overlap behind lever by handle angle (run 84): TARGET recorded orig = negative in all 20 eps, all bins (median -11..-31 mm). TRAIN 34-36 median / p05 23-25 / min 14.
  V4 predicted (tip -20): turn 26-32 / p05 15-17 / min 5 ; pull 38. Shortfall because realised shift in turn only -37..-41 mm.
- Cause of turn shortfall (run 87): NOT the shift estimate (along err <=1.7 mm, normal <=3.3) and NOT hold-dominated averaging (V8 phase-balanced, V9 no-hold: no change, run 86).
  It is the constant joint matrix A applied to a rotating shift direction: exact shift via A_v4 gives -37.6 at mid turn, right at q=0 and q=pi/2.
- V10 = V4 + bump term: joints' = joints - A*Delta - g*bump, bump = sin q + cos q - 1 = w_b.Delta - 1 (affine in the Delta the edit already computes, w_b = [-e_bar_x,-e_bar_y,1]/0.045,
  e_bar = mean horizontal lever dir), g (7,) = bump-weighted average of exact-IK residual joint shift over near pre-open successful train states (n=2663) = [0.027 0.013 -0.059 0.056 -0.096 -0.059 0.115].
  G_V10 = G_V4 + outer(g_full, w_b), constant -g_full (g_full rows 14:21=-g, 21:28=sin(Q_mid)g, 28:35=-cos(Q_mid)g). Rank still 3. bump ~0 in approach (-0.02+-0.04), pull (0.08), hold (0.01): handle at 1.57 there.
- V10 vs V4 numbers:
  realised shift along lever (run 89): approach -44.0/-44.2; turn bins -41.9,-41.4,-42.7,-45.1,-48.2 vs -40.3,-37.5,-36.7,-37.9,-41.1; pull -48.6/-47.4; hold -44.7/-44.6; normal err turn <=2 vs 6; rot 0.2 vs 1 deg.
  equivariance at exactly -45 mm displaced state (run 91), joint-action rms: turn 0.20/0.15/0.18 vs 0.58/0.82/0.71; gripper 0.13/0.09/0.14 vs 0.33/0.51/0.48; approach 0.13 vs 0.19; pull 0.27 vs 0.42; hold 0.35 vs 0.34.
  along-lever attractor (run 97): turn -35.6/-38.2/-44.1 vs -34.7/-34.6/-38.8; approach -41.5 vs -41.9. Pull '-62' is artefact of weak slope (-0.18/mm); hold slope ~0.
  command mismatch mm/step (run 98): turn 4.0/3.8 vs 11.5/10.1; early pull 4.9 vs 8.0; late pull 7.7 both; hold 7-9 both (commands themselves 35-58 mm/step). Pull direction preserved (d_n 0.25 of -30).
  own resting state (run 99): mismatch 0.02-0.10 both; V10 rests at -41.7/-43.9/-48.3 in turn vs -39.0/-37.3/-41.1.
- Target recorded states (run 100): V10 commands inward along lever in 97-100% of near-handle states (-21..-34 mm/step, orig -17..+2), gripper open, lift, toward door = re-approach over the lever.
- Training failures (run 94): 5 of 6 never turn handle; fingertip 17.2-19.7 mm BELOW lever centreline at crossing (successes all > -16.4, median -9.8), finger then stays beyond tip. Crossing clearance fine (4.6-11 mm).
  6th failure (ep 11): hook overlap only 1.1 mm, loses handle at q=0.78 -> hook depth is the margin to protect.
  Edit raises hand +5.1..5.4 mm (sd 1.5, min 2) at crossing -> 0 of 100 train start states below -17 threshold (run 95). Predicted crossing clearance to short tip: V10 1.5/2.5/7.0 (train 1.0/1.8/6.0).
- Base cylinder (assumed r 25 mm, unverified) (runs 92-93): only the PALM corner comes near (fingers >=24 mm). V4: pull p05 -4.7 / median -0.2, hold p05 -2.3; V10 additionally turn p05 ~-0.1, min -4.7.
  Box-corner model is conservative (real hand rounded); contact with a part on the handle axis cannot turn handle or move door. Decided to keep nominal 45 mm (kappa=1), not reduce.
- Still open: nothing essential. Possible extra checks: far-field/initial transient for V10 (expected same as V4), final write-up.
"""
with open('/work/notes.md', 'a') as f:
    f.write(notes_add)
print(open('/work/notes.md').read()[-1500:])
```