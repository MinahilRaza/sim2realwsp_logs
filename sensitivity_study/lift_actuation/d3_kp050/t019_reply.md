HYPOTHESIS: The target delays every action (arm and gripper) by 3 steps (150 ms) and halves the joint controller stiffness (kp about 25 instead of 50, still critically damped), so the high-gain lateral/wrist loop (j0, j2, j4, j6) limit-cycles and the gripper closes prematurely. A modest change in cube friction is not fully excluded.

The recheck mostly clears the alternatives, but less strongly than I had claimed. Payload residuals are identical (j1 0.064±0.001 in both, n=99 and 11), and the finger closing transients have the same shape and speed. At matched eef speed above 1.5 mm/step the slip is the same (0.035 vs 0.030, 0.030 vs 0.032 mm/step), and the target simply moves faster while holding (1.85 vs 0.64 mm/step). The evidence is mixed in three places: slip barely correlates with speed within either environment, the target is higher in the slow bin (0.026 vs 0.011, only 96 windows), and shallow grasps slip 3–5× more at 1–2 mm/step (28 target windows). A large friction or mass change is therefore unsupported and a modest friction drop remains possible; edit B does not address it. I will correct the notes, including an honest count of the settings I compared, and verify that the saved edit is unchanged.

```python
Wc=current_weights(); ok=all(np.array_equal(Wc['W2'][j],load_original('W2')[j]*SB[j]) for j in range(7)) and np.array_equal(Wc['W2'][7],load_original('W2')[7])
print('edit intact',ok,edited(),'b2 ratio',Wc['b2']/load_original('b2'))
open('/work/notes.md','a').write("""
## Corrections (run 18)
- Run 11 'no friction/mass change ruled out' was too strong. Run 17: payload resid equal (0.064 both), closing transient equal, slip equal at matched speed >1.5 mm/step; but slow bin (96 win) and shallow grasps (28 win) slip more in target, and slip~speed corr is ~0 within env. Modest friction drop NOT excluded; edit B does not address it.
- Run 6 reading 'cube lost after negative a7' holds only for part of the losses (seeds 3, 8, 14 lost with a7 mostly >0).
- Original rho on all sampled states: train states 1.086/1.160 (med/p95), target states 1.060/1.138. Edit B: .918/.958 on 320 states. 'robust' at k=5 means 5% of states >1 (p95 1.000).
- Settings compared on the linear model: 19 distinct (run 9: 8, run 10: 3, run 13: 5 new, run 15: 3 new). Hand-picked. A was first choice, failed its pre-stated check 2 (j3 drive .99->.905), replaced by B after seeing run 15. B vs D is a near tie (p95 .958 vs .962). No closed-loop test of any of them.
""")
```