HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.6 vs ≈1.1, kp unchanged; robot1 unchanged); due to per-step target re-anchoring the arm responds ~1.7–1.8× more strongly per unit command and carries momentum, so robot0 overshoots and knocks/tilts the pot.

Re-ranking by tail cost gives no materially better set of units (per-unit 99th-percentile costs are all 0.03–0.09; the 0.3–0.5 tail comes from rare coincidences of several units), so I keep the current selection. To finish, I illustrate the edit on the fastest recorded target states (e.g. ep 8 around step 50 where |v0| reaches 0.33 rad/s) — the edited commands should oppose the joint velocities — and write the final notes including the comparison of the three alternatives (input-column rescale, output-row rescale, explicit velocity feedback) with their numbers, which supports the choice of the explicit damping pathway.

```python
i=8
print("target ep8: step | v0 | orig a0 | edited a0 | sum over joints of (edited-orig)*sign(v) (negative = braking)")
for t in range(44,58,2):
    o=tg['obs'][i,t]; xo=normalize(o[None]); ao=np.clip(preclip_from_x(W,xo),-1,1)[0,:7]; ae=np.clip(preclip_from_x(Wcur,xo),-1,1)[0,:7]
    print(t, o[40:47].round(2), ao.round(2), ae.round(2), round(float(np.sum((ae-ao)*np.sign(o[40:47]))),2))
with open('/work/notes.md','a') as f:
    f.write("""
## Comparison of alternatives (numbers)
- A (scale W0 cols 40-46 by s=2): slopes [-6.8,-0.2,-2.6,-7.9,-7.2,-4.0,-3.1]/rad/s (joints 1,2 not fixed), collateral mean|da| on robot1 actions
  0.07-0.14 and grippers 0.06-0.07 (train states). Rejected.
- C (scale W2 rows 0-6 by 0.6): would cut sustained holding commands (joints 2,3,5 need 0.5-0.8 to carry the pot) and reduce learned damping. Rejected.
- B (explicit robot0 velocity feedback, saved): slopes [-6.6,-3.0,-4.7,-7.2,-6.5,-5.0,-4.3]; robot1/gripper collateral mean 0.03-0.06 (q99 0.15-0.32,
  from freeing 14 units), robot0 action change concentrated in approach/lift (mean 0.15-0.18 target), holding 0.07. Cross-slopes unchanged.
- Freed units: layer0 [7,20,230,17,221,223,88] -> pre0 = 1.5*v_j (W0[k,40+j]=1.5*std_j, b0=1.5*mean_j); layer1 [150,107,155,71,76,70,166]
  with W1[m,k]=1, b1=0; W2[j,m] = -2.0 (= -c/alpha, c=3). Means of freed units moved into b1/b2.
""")
print(open('/work/notes.md').read()[-1500:])
```