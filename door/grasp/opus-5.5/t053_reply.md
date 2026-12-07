HYPOTHESIS: The weaker target fingers stall whenever the policy's lateral push exceeds about +30 mm (z < -5), the push it gives when finger 2 reads "fully open". Because the policy reads aperture from finger 2 only, it cannot see that the handle-side finger 1 is pinned. In hold, the one-sided grip (finger 2 closed) is read as "nothing grasped" and the pull drops.

The stall count settles the A1 vs alpha = 0.5 choice for the jam pathway. In the deep band (finger 1 < 25 mm), A1 cuts stall-regime states from 297 to 18; ep5 goes from 247 to 17. Alpha = 0.5 only reaches 230, with ep5 at 228. Neither variant fixes the shallow band (25-34 mm: 45 → 38 for A1), which is almost all ep14 (39 → 33). Shallow jams remain a residual failure mode. In training opening states the change is small (lat > 30: 50 → 45 of 278), as expected from an edit that is neutral for symmetric fingers. Before going further, I will record these findings in the notes, since runs 41-52 added the main quantitative evidence. In the same block I will trace ep9, the long jam where A1 turns a -2 lateral push into a -38 retreat. If that retreat would free finger 1, I expect finger 1 sitting below fully open with the lever pressing it and the original x/z push pinning it.

```python
notes_add = """
## Session 2 findings (runs 41-52)
- BUG FIXED run 45: run-41 loop overwrote globals O,A with target data; restored O=Otr, A=Atr (side_report uses O).
- Gripper sequence (both envs): closes to ~1 mm during transport (t0-25), opens when d<5 cm (t30-50) at ~1.3 mm/step in BOTH envs
  -> not slow opening; weak finger 1 loses against lever under sideways push. 'Open earlier' timing fix rejected (finger would still meet lever).
- ep14 (shallow jam): handle stuck at local y=+0.030 (train slides to 0 by t72), q1 31-34 mm, q2 -40; finger 1 on lever, handle turned 0.91, hinge 0.02.
- Escapes (ep7 t88, ep16 t50): lateral push dropped (+40->0 / +33->+12..20) and z push became positive; finger1 reopened, lever slid in.
- Hinge table: 14/17 opened target eps hold 0.36-0.40; ep1 only marginal (max 0.303 -> 0.271). Train fails ep9, ep11 (target succeeds).
- ep1 hold: q2 drifts -6.7 -> -0.3 mm, q1=40 (one-sided grip): pull 53 -> 21-24 ('closed = lost' reading). Train ep1 [15,-4] pulls 30-38.
  Pull at t300: orig 22, A1 46, alpha0.5 37.
- Input sweep (orig weights): lateral push vs q2 reading consistent: -0.04:+29..39, -0.02:+10..27, -0.01:~0, 0:-18..-29 (z rises).
- DATA MODEL (finger1 opening rate, lever beside f1, d<5cm): TARGET stalls when lat push >30 (342 states, 0.08 mm/step) but opens at
  lat 10-30 (~1 mm/step), <=0 (2.2). TRAIN opens ~1.3 mm/step in all bins. => target finger can resist only ~<30 mm lateral push.
- Stall-regime counts (lat>30) target opening states: deep band q1<25: orig 297, A1 18, a0.5 230 (of 342); shallow 25-34: 45/38/43 (of 99, mostly ep14).
  ep5: 247 -> A1 17 / a0.5 228. Train opening states lat>30: 50/45/47 of 278.
- phase_metrics (pull effort mm, a7 mean): train orig turn16.8 pull51.7 hold39.2 | A1 15.8/56.0/46.5 | a0.5 16.2/54.3/43.4
  target orig 13.9/44.7/33.7 | A1 13.0/55.0/53.8 | a0.5 13.4/51.3/44.9. a7 sign agreement train pull: A1 73%, a0.5 83% (A1 closes more).
- B (reflex detector/relay, built earlier) barely changes jam pushes (ep5 +38..+49) -> rejected.
- Conclusion so far: A1 (alpha=1) is the best input-pathway edit; alpha=0.5 insufficient for deep jams. Residual: shallow jams (ep14-type).
"""
with open('/work/notes.md','a') as f: f.write(notes_add)
ts=list(range(40,290,20))
print('TARGET ep9 recorded'); trace_push(Otg, Atg, 9, ts)
cA=cmd_local_batch(Otg[9,ts], act(Otg[9,ts],W_A1))
print('A1 push:', ' '.join(f't{t}[{c[0]:+.0f},{c[1]:+.0f},{c[2]:+.0f}]' for t,c in zip(ts,cA)))
```