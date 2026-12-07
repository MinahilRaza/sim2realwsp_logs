HYPOTHESIS: The target cube is about 3x heavier, so the policy's torque-like commands supply payload support sized for the light training cube (0.91 against the 2.52 mm/step-equivalent now needed). Held cubes sag and slip lower, and marginal grasps stall pressing the cube on the table. The gripper-closed payload feed-forward (Fix A) restores the training force balance.

The final offline check is consistent with the prediction. With Fix A, every successful episode's final cube height is predicted to rise by about 3 mm: target mean 0.8578 → 0.8609 m, worst case 0.8431 → 0.8465 m; training 0.8635 → 0.8664 m. The prediction uses each episode's own command change (+1.63 mm/step) and loop gain (0.53-0.59). Across all 144 grasp-closure windows in both datasets, Fix A never reduces the upward command: it ramps in smoothly, minimum +0.02 and mean +0.32 mm/step over the first 15 steps. The edit was first saved in the earlier session. To make the submitted state easy to audit, I will re-save the identical tensors in one self-contained step from the stored dff, and verify the saved files bit-for-bit against make_fixA(original, dff). I will also mark the final state in the notebook. Nothing in the numbers should change; any mismatch would mean the earlier save differed from what I analysed.

```python
Wfinal=make_fixA(Wor,dff)
save_edit('W2',Wfinal['W2']); save_edit('b2',Wfinal['b2'])
Wc=current_weights()
print("edited:",edited(), "| W2 match:",np.array_equal(Wc['W2'],Wfinal['W2']),"b2 match:",np.array_equal(Wc['b2'],Wfinal['b2']),
      "| others original:",all(np.array_equal(Wc[k],load_original(k)) for k in ['W0','b0','W1','b1']))
shutil.copytree('/work/edited','/work/best_1',dirs_exist_ok=True)
with open('/work/notes.md','a') as f: f.write("""
## FINAL (run 73): re-saved FixA identically (W2[:,191]+=dff/2, b2+=dff/2, dff=[0,-0.04638,0,0.02659,0,0.02197,0,0]).
Offline predictions (run 72): held cube +2.9-3.1 mm in both envs (target cz_end mean .8578->.8609, min .8431->.8465); closure windows never lose lift (min +0.02 mm/step); a7 bit-identical; approach unchanged.
Expected target success: modest gain over 85% (17/20 recorded); stalls get training-equivalent force balance; diagonal-grasp slip-outs (friction-limited) not addressable by weights without a risky wrist-yaw controller.
""")
```