HYPOTHESIS: The target cube is heavier. Once grasped, the joint-impedance arm (gravity compensation covers only the arm) needs a larger sustained lifting action. The policy supplies part of it through position feedback (j1 action shifts by −0.057 ± 0.007 across 17 matched episodes, eef a few mm lower), but in marginal grasps the cube slips/drops or is not raised above 0.84 m.

The held-phase comparison is very consistent. In all 17 episodes held in both environments, the target policy outputs a more negative joint-1 action (mean shift −0.057, se 0.007) and more positive joint-3/5 actions (+0.016, +0.020). The eef sits a few mm lower and the finger width is usually larger. This is the signature of an extra downward load that the policy's feedback partially compensates, i.e. a heavier cube; a friction change alone would not alter the arm's load. Now I need to see how the four failures/near-failures unfold (ep 6 stuck low, ep 15 never grasped, ep 16 grasp very late, ep 18 late lift). That tells me which part of the behaviour must change: lifting strength, grip, or re-grasp. I will print time series around grasp and lift for these episodes in both environments.

```python
def ts(i, ts_, O, A, R):
    for t in ts_:
        print(f"  t{t:3d} cz {O[i,t,2]:.3f} ez {O[i,t,47]:.3f} d {np.linalg.norm(O[i,t,7:10]):.3f} w {O[i,t,56]-O[i,t,57]:.4f} tilt {tilt(O[i,t,3:7]):5.1f} a1 {A[i,t,1]:+.2f} a3 {A[i,t,3]:+.2f} a5 {A[i,t,5]:+.2f} a7 {A[i,t,7]:+.2f} r {R[i,t]:.2f}")
for i in [15,16]:
    print('EP',i,'TRAIN'); ts(i, range(84,140,4), Otr,Atr,Rtr)
    print('EP',i,'TARGET'); ts(i, range(84,140,4), Otg,Atg,Rtg)
```