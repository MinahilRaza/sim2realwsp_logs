HYPOTHESIS: the target environment delays all actions by 2 steps and roughly halves the arm stiffness; the policy reads the task phase/gripper timing from joint-velocity patterns, so the 0.72× velocities make it close prematurely; rescaling the velocity input columns of W0 by 1/0.72 restores in-distribution readings and the training-like close timing.

Anticipation via a velocity→relative-position extrapolation is not viable (a constant linear map explains only 10–30% of the 2-step change of the carton-relative position because the gripper frame rotates, and the 2-step shift is only ≈0.05 normalised units anyway), so I drop that alternative; the new commits under the rescale also occur with slightly better lateral alignment (median d_xy 0.015 vs 0.017). Before saving, I verify that the policy's joint actions use velocity as damping (∂a_i/∂v_i < 0), so that reading 1.39× velocity makes the approach smoother rather than destabilising it, and I record the per-joint sign of this sensitivity. Then I save the edit (W0 columns 35–41 × 1.39), copy it to /work/best_1 and update the notes.

```python
# damping check: finite-difference sensitivity of a_i to normalised v_i on training approach states
Xs=normalize(tr['obs'][lab_tr==1][::3]); base=fwd_x(Xs)
dmp=np.zeros(7)
for j in range(7):
    xp=Xs.copy(); xp[:,jv.start+j]+=0.1; dmp[j]=((fwd_x(xp)-base)[:,j]).mean()/0.1
print('mean d a_j / d x_vel_j (normalised) on approach states (negative = damping):', np.round(dmp,3))
# also the fraction of states where the sign is negative
sg=np.zeros(7)
for j in range(7):
    xp=Xs.copy(); xp[:,jv.start+j]+=0.1; sg[j]=np.mean((fwd_x(xp)-base)[:,j]<0)
print('fraction negative:', np.round(sg,2))
# SAVE the edit: velocity columns x 1/0.72
scale_v=1/0.72
W0_new=load_original('W0').copy(); W0_new[:,jv]*=scale_v
save_edit('W0',W0_new)
import shutil; shutil.rmtree('/work/best_1',ignore_errors=True); shutil.copytree('/work/edited','/work/best_1')
print('edited:', edited(), ' check scale:', np.round((load('W0')[:,jv]/load_original('W0')[:,jv]).mean(),3))
with open('/work/notes.md','a') as f:
    f.write("""
## Mechanism (runs 46-63)
- a7 (gripper) is driven mostly by joint_vel (swap attribution: +-3..7 pre-activation), relative position only ~+0.1..1.
- Target joint speeds (0.21-0.24 rad/s all phases) lie below training range (0.29-0.36) -> out of distribution -> premature close at dz 0.09-0.12.
- Gripper also delayed 2 steps, same closing rate. Acc channel scale ~0.5 but timing differs; zeroing acc breaks post-release behaviour (40% a7 flips) -> leave acc.
- Bias shift on a7 rejected (hold-phase pre7 5th pct -0.19 -> spurious opens). Anticipation edit infeasible (velocity->rel pos map R2 0.1-0.3, shift ~0.05 norm units).
## EDIT 1 (saved run 63, copy in /work/best_1): W0[:, joint_vel cols 35-41] *= 1/0.72 = 1.389
- recorded-state checks: target premature commits removed/delayed (ep2 48->131, ep16 56->153, ep9 82->109, ep1 138->156); ep10,15 still high on recorded states.
- training: commit shift median 0 (p90 6), commit height 0.053 vs 0.055; release delay median 1 (max 4) and still over compartment 0.83; mean|da| joints 0.084, grip 0.124 (mostly during approach chatter); hold/carry a7 sign flips 1-2%.
- alternative output-gain (W2 joint rows x1.39) does not change a7 on recorded states (does not address the mechanism; descent commands saturated) -> rejected.
""")
```