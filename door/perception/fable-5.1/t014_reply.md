HYPOTHESIS: the target's handle-position observation carries a fixed world-frame +1.0 cm x bias plus ~3 mm i.i.d. noise; the bias moves the finger-opening point 1 cm toward the lever tip (clearance 1.9 cm instead of 2.9 cm), so the door-side finger hits the tip in the low-clearance tail; subtracting the bias at the network input (b0 shift on channels 3 and 10) restores the training clearance distribution.

The sorted training clearances show that every episode with clearance between 2.4 and 3.8 cm succeeded at grasping (the four failures in that range, dz ≈ −0.019, slipped during turning, a different mode), and only the two smallest clearances (1.8, 2.1 cm) failed — so a larger clearance is never harmful in the observed range, while the target's biased mean (1.9 cm) sits right at the failure threshold. This supports exact bias compensation, and suggests a small extra margin would not hurt. Before saving, I will inspect how strongly the first layer relies on each handle-related channel (to judge the noise pathway) and apply the exact compensation (1.00 cm, the measured bias) as candidate A; then I will evaluate it on all target observations: the predicted actions at the recorded finger-opening states should correspond to "not yet open / keep approaching" as in training states with the same true geometry.

```python
colnorm = np.linalg.norm(W0, axis=0)
for k,s in F.items():
    print(f"{k:18s} W0 column norms {colnorm[s].round(2)}")
# effective sensitivity of pre-activations to 1 cm raw change per channel = colnorm/std*0.01
sens = colnorm/std*0.01
print("pre-activation L2 sensitivity to 1 cm: handle_pos", sens[3:6].round(2), " h2e", sens[10:13].round(2), " door_pos", sens[0:3].round(2), " door_to_eef", sens[7:10].round(2), " eef_pos", sens[49:52].round(2))
# save candidate A: exact bias compensation (1.00 cm on channels 3 and 10)
shiftA = np.zeros(64); shiftA[3] = -0.010; shiftA[10] = -0.010
b0_A = load_original('b0') + load_original('W0') @ (shiftA/std)
save_edit('b0', b0_A)
print("edited tensors:", edited()); print("max |b0 change|", np.abs(b0_A-load_original('b0')).max(), " mean", np.abs(b0_A-load_original('b0')).mean())
```