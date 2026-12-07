HYPOTHESIS: The 1.2x larger target pot puts the handle bar 2.8 cm higher (and 1.4 cm farther out). The policy's early feedforward descent, calibrated for the training bar height, brings the fingers to bar height while still inward, so they land on the bar or rim. Its joint-configuration height set point then keeps pressing them there and later holds the pot 2.8 cm too low.

Run 78 built the three candidates as real weight edits, and all are nearly neutral in the training environment. Mean action change there is 0.007-0.015, and training hold height moves by only -0.1 cm. On target states they act as intended. Predicted target hold height rises:
- A (perception): +1.0 cm;
- B (gated drive): +2.1 cm;
- C (A plus 0.75 of B): +2.4 cm.

A's shoulder/elbow-only shift moves the hold set point less than the full 2.8 cm, because the hold regulation also reads the wrist joints.

Next I'll save these findings to the notes. Then I'll check the actual edited networks closed-loop in the approach model on 20 target and 30 training seeds, measuring crossing step and radial offset, predicted stuck rate and hover rate. I'll also confirm gripper commands are essentially unchanged. A candidate is worth keeping if it lowers the target stuck prediction without changing training approaches.

```python
open('/work/notes.md','a').write("""
## Runs 56-78 (approach mechanics & candidates)
- Approach: early descent (t<20) is feedforward (~4cm in 20 steps from rest), later endpoint/hold regulated by joint config (absolute height ~0.92-0.93).
  Hold height feedback via q/cos/sin (world +2cm -> cmd z -0.006); pot/handle z not used. Being higher -> policy pushes inward (coupled path).
- Target successes hold pot bottom 12.4cm (min 10.4) vs train 15.3 -> hold set point 2.8cm too low (near 10cm threshold).
- Recorded stuck predictor: radial offset when gripper first <3cm above bar; target crosses at t~12, rad -5.3..-6.5cm; train t~22, -2.7cm.
  binned P(stuck): <-7cm .64, -7..-5 .22, -5..-3.5 .17, -3.5..-2 .07, >-2 .04
- Ungated b2 upward bias: train hover risk (bias .45 -> 57% hover in model). Full-joint DQ perception: big rotation artifacts; arm-only (joints 0-3) DQ ok.
- Candidates (run 78; not saved yet): A = gated perception (cue=(h0z+h1z)/2-potz-0.06; perceive joints0-3+eef lower by 2*cue);
  B = gated upward drive via repurposed h0#7 (reads cue, tanh(2(s-.5))) and h1#150 -> W2 upward joint dir, amps .42/.60 (hold-calibrated);
  C = A + 0.75B. Train neutrality |da| .007/.011/.015; target hold dh +1.0/+2.1/+2.4 cm.
""")
def eval_weights_model(Wn, D, eps, T=61):
    P={0:[],1:[]}; G=[]
    for ep in eps:
        trj, acts = model_rollout(Wn, D, ep, T=T); d0_,d1_ = handle_frame_path(trj); P[0].append(d0_); P[1].append(d1_); G.append(acts[:,[7,15]])
    return {r:np.array(P[r]) for r in (0,1)}, np.array(G)
for Wn,nm in [(Wc,'orig'),(WA,'A'),(WB,'B'),(WC,'C')]:
    for env,D,eps in [('TRAIN',tr,range(30)),('TARGET',tg,range(20))]:
        P,G = eval_weights_model(Wn, D, eps)
        print(f'{nm:5s} {env:6s}', cross_stats(P), f'| grip a mean t<30 {G[:,:30].mean():+.2f}')
```