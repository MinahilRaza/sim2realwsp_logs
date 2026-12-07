HYPOTHESIS: the target arm controller has a 2-step command dead time and about half the stiffness (ω≈5 vs 7 rad/s); the policy relies heavily on joint velocity/acceleration feedback (its strongest inputs) which is tuned to an immediately responding arm, so in the target its high-gain velocity nulling produces slow large limit cycles and a much slower approach, breaking the learned arm–gripper coordination.

The sensitivity table shows joint_vel and joint_acc are the dominant inputs for every joint action (summed normalised sensitivity 0.9–2.1, versus 0.2–0.5 for eef_pos), and milk_to_eef_pos is next; 58–88% of joint outputs are saturated, consistent with bang-bang control. Next I will get the signed structure of that feedback: the mean signed Jacobian of each joint action with respect to its own joint's position, velocity and acceleration (in physical units), to see whether it acts as negative velocity feedback (damping) and how large the gain is; I will also check how the gripper command depends on the finger position and the relative carton position, because the gripper mis-timing is the proximate cause of the toppled cartons.

```python
sig = np.sqrt(NORM['obs_var']+NORM['epsilon']) if isinstance(NORM, dict) else None
print(type(NORM), NORM.keys() if isinstance(NORM, dict) else NORM)
```