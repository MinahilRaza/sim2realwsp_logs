HYPOTHESIS: The target carton is about 3.8 cm shorter (centre 1.9 cm lower, top at about 0.924 m instead of 0.962 m). The policy closes the gripper at the training hand height, so in the target the fingers pinch the gable top.

The diffs show that every candidate repurposes the same units: layer-0 units 88 and 222 and layer-1 unit 82, which feeds the gripper output.
- WA2 and WA2b are height gates whose b0[88] differs by 2.0, which means a 0.5 cm difference in s0.
- WB is the "contact-only" variant. It holds the fingers open (−2.2 on the gripper output) while the fingers are wide open and the carton is in the start bin. Only the policy's own strong contact reflex (pre-activation of 3–5) can override it.

Next I will recover s0 and fw0 from the stored biases. I will also check where A2's many close-to-open flips happen: by episode outcome, by phase, and by hand-minus-top height. This tells me whether they are harmless or a risk. Recording these definitions in the notes will keep the reconstruction from being lost again.

```python
mean_, sdv_ = NORM['obs_mean'], np.sqrt(NORM['obs_var']+NORM['epsilon'])
iez = O['eef_pos'].start+2; imz = O['milk_pos'].start+2; ig0=O['gripper_qpos'].start
c_ = mean_[iez]-2*mean_[imz]+0.80
for nm in ['WA2','WA2b']:
    print(nm,'s0 =', round(c_ - globals()[nm]['b0'][88]/400,4))
print('WB fw0 =', round(mean_[ig0]-mean_[ig0+1] - WB['b0'][88]/300,4))
print('y0 (u2) =', round(mean_[O['milk_pos'].start+1] - WA2['b0'][222]/50,4))
# where do A2b flips happen?  (s-gate signal stored in str_/stg_ presumably = ez - top)
print(str_.shape, stg_.shape, gO.shape, otr.shape, otg.shape)
with open('/work/notes.md','a') as f:
    f.write("""
## Candidate edits reconstructed (run 43-44)
- All gates repurpose L0 units 88 (and 222), L1 unit 82 -> gripper out a[7]; their mean contributions folded into b1/b2.
- build_gate2(Wbase, cond, ...): u1=88 condition, u2=222 carton-y (gate off when carton y>y0=0, i.e. out of start bin), v=82: W2[7,82]=-K/2, b2[7]-=K/2 => push open by K when gate on.
  cond='height': u1=tanh(400*(ez-(2mz-0.80)-s0)) => fingers held open while hand above carton top+s0 (top=2*mz-0.80 = floor + full height, valid for any resting carton).
  cond='open'  : u1=tanh(300*(fw - fw0)) => 'contact-only' latch: open push while fingers wide open; only strong learned contact reflex (g_pre 3-5) overrides it (WB, K=2.2).
- WP = perception shift of carton z: negligible change (no height pathway).
""")
```