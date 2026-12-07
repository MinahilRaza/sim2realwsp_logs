HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.4 cm constant bias along the finger axis, because its lateral command weights the arm's own absolute displacement more than the cube's; removing the absolute-y pull and the bias (edit L04, now saved) centres the descent and should avoid fingertip-on-cube collisions.

The difference-in-prediction estimate says L04 reduces the finger-axis offset from mean +0.56 cm (sd 0.62, 43 % of episodes beyond 0.7 cm) to −0.09 cm (sd 0.25, 1 % beyond 0.7 cm), and all 20 target episodes would have offset+extent ≤ 4.05 cm (below the smallest observed collision at 4.59 cm). L04 is saved and backed up in /work/best_2. Now I update the notebook and then look at the remaining failure class that both environments share — grasps on cubes rotated ~35–45° relative to the fingers (7 of 9 training failures, target eps 10 and 15) — to see how they fail (slip-out vs sag vs never grasped), since that determines whether the sag edit already covers them or something else is needed.

```python
notes_add = """
## Session 2 (runs 41-59): lateral approach fix
- Finding: lateral offset along finger axis is a deterministic steady-state error, not noise: off_f = -0.53cm - 0.361*(cube_y - mean) (resid sd 0.13cm);
  x: off_p = +0.42cm + 0.52*(cube_x - mean). Gripper yaw fixed (-86.3 deg, no alignment to cube yaw). All 4 target collision eps (2,6,16,18) have |off_f| 1.4-1.5cm;
  eps with |off_f|<=0.85 never collided even at 45deg yaw. Empirical collision threshold: offset+half-extent >= 4.59 collides, <= 3.93 fine.
- Mechanism (counterfactuals on descent states, vy proxy): dvy per cm: arm displaced +y (joints+eef+g2c) -0.042, cube displaced (cube_y+g2c_y) +0.027 -> settle ratio 0.64 = observed slope.
  Decomposition of arm pull: g2c -0.024, eef_y -0.0096, joints -0.0085, cube_y +0.0039. Quasi-static settle predictor (arm dy where vy=0) reproduces recorded offsets (corr 0.89).
- Rejected: amplify perceived cube displacement (k=1.56 needed; makes cube look off-centre in gripper while holding: hover vz -0.0006 per cm, i.e. ~-1cm hover height per cm);
  g2c gain x2 (ratio only 0.79); eef_y compression alone (slope 0.39->0.245).
- EDIT L04 = base(A+B+D) + V1 + gated shift:
  V1: remove_abs_lateral(axis=1): zero eef_y column (replaced by its reference value), remove joint-space response to Jp[:,1] via raw q columns
      (dW = c_i*J[1,:], cos/sin linearised at late-descent q_ref; leaves x/z/nullspace joint responses unchanged); keeps cube_y. ratio 0.65->1.02, settle slope 0.39->-0.06.
  gated shift: perceived cube y (cube_y+g2c_y) += 0.4cm * g, g=(qd'-0.0205)/(0.04-0.0205), qd' = remapped half-opening (1 when open, 0 at hold) -> hover untouched.
  Checks: settle (diff-in-prediction) train +0.56->-0.09cm (sd 0.62->0.25), target +0.52->-0.05; target max offset+extent 4.05 (was 4.92; 4 eps >=4.59).
  approach vy now tracks g2c_y (corr 0.02->0.69), vx/vz unchanged; hover vz tr 0.00081->0.00115, tg 0.00125->0.00141; hover a7 mean tg 0.37->0.30 (held fingers do not move on a7<0 steps, so harmless);
  recovery re-open decisions preserved; joint-2 saturation 1.5%->4.1%; |h0|>0.99 frac unchanged 0.018. Saved run 59, backup /work/best_2 (best_1 = A+B+D only).
"""
with open('/work/notes.md','a') as fh: fh.write(notes_add)
# failure modes of train failures and target eps 10, 15
print(hover_stats(otr, dtr.succ.values, hs_tr, [8,22,37,38,57,65,84,86,89]).to_string(index=False))
print(hover_stats(otg, dtg.succ.values, hs_tg, [10,15,2]).to_string(index=False))
# cube z time course for a few: when does the cube leave the gripper?
for i in [8,22,37,38]:
    cz=otr[i,:,2]; lifted=np.where(cz>0.835)[0]
    print('train ep %d: first lifted t=%s, last lifted t=%s, frac lifted %.2f, final cz %.3f, qs final %.4f' % (i, lifted[:1], lifted[-1:], (cz>0.835).mean(), cz[-1], otr[i,-1,56]-otr[i,-1,57]))
```