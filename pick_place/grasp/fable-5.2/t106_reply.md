HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers have not caught the carton when the hand reaches grasp height; the hand then keeps descending until the palm bumps the carton top (disturbing it) and lifts with open fingers, and the release also finishes ~13 steps late.

The edit is saved and passes the mechanical checks. Arm actions are bit-identical on all 60,000 recorded observations (only the gripper row changed). The gripper pre-activation rises by +0.89 to +0.90 in the approach (minimum +0.81), is nearly unchanged in the early hold (-0.19 to -0.29, never enough to open), and drops by 2.0 in the last six steps before the open command. The open command is advanced by a median 9 steps in both state sets, and close commands after release do not increase (27% against 28% on target states). I will now record this state in the notes, keep a copy of the edit, and print the per-episode check on the 20 recorded target episodes for the final edit: the replayed opening at the reversal against the grasp opening, and the opening when the fingers pass the carton top.

```python
import shutil
os.makedirs('/work/best_1', exist_ok=True)
for f_ in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited', f_), '/work/best_1/')
with open('/work/notes.md', 'a') as f:
    f.write("""
## Runs 84-105
- Alternatives (slow replay on train states, gap to grasp opening at reversal): original 13.8mm (ok5 13%); qvel input x3.1: 14.1mm (no help); bias +0.7 ungated = same in approach but
  13 close cmds in release window (bad); approach +0.7 via A-units: 1.9mm; phase-unit kappa -> 8% spurious opens after reversal (bad).
- Release: train releases on the fly, slack only ~5 steps (p10 1) before carton leaves margin -> never release earlier than train. Late release is forgiving (hand hovers at 5mm/step).
  kappa 2.0 -> advance median 9 (p90 13). Units 74,180 leak in approach -> use only C units [2,76] (clean: -0.99 in approach).
- KEY MECHANISM (seed 22 traces): in train the hand is braked when fingers catch the carton (carton stands on floor) and that stop triggers the lift. In target fingers are too wide,
  hand descends ~16mm further until palm bumps carton top (tilts it), then reverses with open fingers. Late reversals (>=4 steps vs train): seeds 3,4,5,17,21,22 -> 5 of 6 failed.
- Train tolerance to early closing: k60 8-20 -> 19/19 success; w15 60-72mm -> 30/30; only w15<60 or k60>20 shows pushing (83%).
- Arrival-window score (fingers reach carton width after passing top with clearance, site >=8mm below top, <=4 steps after train reversal): orig/FAST 94%, orig/slow 26%,
  delta 0.7: 79%, 0.8: 85%, 0.9: 89%, 1.0: 81% (fitted speed); 0.9 most even over speeds 0.05/0.059/0.071 (81/89/85). Ranking stable under criteria variations.
  Same edit with FAST gripper: ~56% -> expect loss in training env.
- No h1 unit tracks descent progress consistently -> constant approach offset.
- FINAL EDIT SAVED (run 105), copy in /work/best_1: W2[7, A_units] += sA*0.9/14, b2[7] += 0.45 ; W2[7,[2,76]] += -2.0/4 each, b2[7] += -1.0. (delta 0.9, kappa 2.0)
  Checks: arm actions identical on all recorded obs; a7 change: approach +0.90, early hold -0.2..-0.3, last 6 steps before open -2.0; open advance median 9; post-release close cmds unchanged.
""")
rows = []
for e, s_ in enumerate(tgD['seed']):
    s_ = int(s_); trv = int(ls_all[(False, s_)]); etr = int(np.where(trD['seed'] == s_)[0][0]); tg_tr = int(pfs_tr[etr, 1])
    gw_ = trD['width'][etr, min(tg_tr+2, 499)] if tg_tr >= 0 else np.nan
    o = tgD['obs'][e]; dtop = o[:, 51] - (o[:, 9] + 0.08); above = np.where(dtop[:trv] > 0.012)[0]; tc = int(above[-1]) + 1 if len(above) else 0
    Wo_, Ao_, _ = replay(W0d, tgD, [e], trv + 8); Wn_, An_, _ = replay(We, tgD, [e], trv + 8)
    g_use = gw_ if not np.isnan(gw_) else 46.0
    hit = np.where(Wn_[0, tc:trv+9] <= g_use + 1.0)[0]; ta = tc + int(hit[0]) if len(hit) else None
    hit0 = np.where(tgD['width'][e, tc:trv+40] <= g_use + 1.0)[0]; ta0 = tc + int(hit0[0]) if len(hit0) else None
    rows.append(dict(seed=s_, succ=int(succ_tg[e]), trev=trv, grasp_w=gw_, w_top_rec=tgD['width'][e, tc], w_top_edit=Wn_[0, tc], clear_edit=Wn_[0, tc]-g_use, w_rev_rec=tgD['width'][e, trv], w_rev_edit=Wn_[0, trv],
                     arr_rec=(ta0 - trv) if ta0 is not None else np.nan, arr_edit=(ta - trv) if ta is not None else np.nan, depth_at_arr_mm=-dtop[min(ta, trv)]*1000 if ta is not None else np.nan))
tabF = pd.DataFrame(rows); print(tabF.round(1).to_string())
print('finger arrival relative to recorded reversal (negative = before): recorded median %.1f, edited median %.1f; edited arrival <= +4 steps in %d of %d; clearance at carton top >= 4 mm in %d of %d'
      % (tabF.arr_rec.median(), tabF.arr_edit.median(), (tabF.arr_edit <= 4).sum(), len(tabF), (tabF.clear_edit >= 4).sum(), len(tabF)))
```