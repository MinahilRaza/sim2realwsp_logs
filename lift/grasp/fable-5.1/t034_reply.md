HYPOTHESIS: the stiff target contact makes grasps slip/wedge far more often than the soft, impaling training contact; after a slip the lost cube often lies on a side face whose quaternion x/y inputs are 3–8 training standard deviations away and freeze the policy (arm action ≈ 0, gripper stuck), turning a recoverable loss into a permanent failure.

Translating the edited actions into end-effector motion with the fitted B map shows that removing the quaternion x/y pathway converts the frozen closed-finger states into "rise and loosen/open" commands (z +4.5…+6.8 mm per 4 steps, gripper from +1.0 to +0.25 in training ep57/65/89 and from +0.54 to −0.67 in target ep15), i.e. the policy's own recovery routine (rise, open when far, re-approach) is re-enabled, and the open-finger hover (ep84) gets a descending command; in in-distribution states (|quat xy| < 0.1) only 1.1% of training steps and 3.5% of target hold steps change by more than 0.2 in any arm component, so collateral effects are confined. I will now save this edit (W0 columns 3 and 4 set to zero), keep a copy as best_1, update the notes, and then turn to the wedge/asymmetric-grasp states, which this edit does not address.

```python
W0e = load_original('W0').copy(); W0e[:,3]=0.0; W0e[:,4]=0.0
save_edit('W0', W0e)
print('edited tensors:', edited())
os.makedirs('/work/best_1', exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f), '/work/best_1/')
print(os.listdir('/work/best_1'))
Wc = current_weights(); print('check cols zero:', np.abs(Wc['W0'][:,3:5]).max(), ' other cols unchanged:', np.abs(Wc['W0'][:,5:]-load_original('W0')[:,5:]).max())
with open('/work/notes.md','a') as f:
    f.write("""
## Key mechanism (run 22-33)
- Deadlock states (train ep22/57/65/89/84/86 final; target ep15) have cube lying on a side face: cube_quat x or y ~ +-0.7 (train std 0.09 => 7-8 sigma). Policy output then ~0 (frozen). Zeroing W0[:,3:5] unfreezes: closed-finger deadlocks -> rise+open (tg ep15 grip -0.67, z +5mm/4steps), in-distribution actions change in only ~1% of training steps.
- Wedge states (target ep16/18; train ep16/18/37/84...): finger lands on corner of yawed cube when lateral offset at z=0.85 >1.5cm; cube tilts 20-34deg; one finger blocked open; policy dithers/pushes down. No learned abort behaviour exists (1 event/100 eps). Asymmetry |g0+g1| wedge 0.02-0.023 vs target holds 99pct 0.0165 (thin margin); tilt: wedge 21-34deg vs target holds 1-3deg (train impaled holds up to 16deg).
- ep6 target: asymmetric high grasp (fingers 0.0125/-0.033), policy in stationary hold regime at eef 0.84 (cube 0.83): no height anchoring found (virtual height shifts don't trigger lift).
- Lateral centring uses many inputs (cube_pos0, joints, eef quat); scaling gripper_to_cube x,y cols does NOT increase lateral correction and increases premature closing -> rejected.
## EDIT A (saved, run 34): W0[:,3]=W0[:,4]=0 (cube_quat x,y pathway removed; cube symmetric under 90deg rotations, so tilt carries no task info except impaled-tilt artifact). Copy in /work/best_1.
""")
```