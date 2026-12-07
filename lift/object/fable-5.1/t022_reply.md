HYPOTHESIS: the target cube is ~17-20% larger and heavier; the policy's hold set point is lowered by the wider/asymmetric finger readings (untrained input direction) and the heavier payload adds steady-state sag of the joint impedance controller, so the cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube due to uncorrected lateral error along the finger axis.

The quasi-static model with kinematically consistent shifts gives a much steeper height sensitivity (≈0.0006 per cm, the posture carries the height information), so A+B is predicted to raise the hover only by ~0.4-0.6 cm (ep 10: 0.839→0.843, ep 15: 0.839→0.845) — helpful but not robust. Decomposing: the policy's set point (command = 0) in target ep 10 lies only 0.7 cm above the sagged height, i.e. ~1 cm below the training twin's set point, and the payload-induced sag below the set point is ~0.7 cm (vs ~0.15 cm in training); fixing the fingers recovers ~0.5 cm of the set-point gap, so something else lowers the set point too. I will decompose the command difference between matched hover states (target ep i vs training twin ep i) by substituting input groups from the training twin — fingers, cube quaternion, gripper-to-cube, eef quaternion, joint velocities/accelerations, and the height/posture group — to find which inputs account for the remaining set-point gap; the group whose substitution brings the target command to the training value identifies the next pathway to correct.

```python
groups = {'fingers':list(range(56,60)), 'cube_quat':list(range(3,7)), 'g2c':list(range(7,10)), 'eef_quat':list(range(48,56)),
          'jvel_acc':list(range(31,45)), 'height_posture':[0,1,2]+list(range(10,31))+[45,46,47]}
pairs = [i for i in held_eps if succ_tr[i]]
acc = {g:[] for g in groups}; acc['all']=[]; acc['base']=[]; acc['twin']=[]
for i in pairs:
    O = otg[i,-100:,:]; T = otr[i,-100:,:].mean(0)
    b = vz(act(O)).mean(); acc['base'].append(b); acc['twin'].append(vz(act(otr[i,-100:,:])).mean())
    for g,cols in groups.items():
        O2 = O.copy(); O2[:,cols] = T[cols]; acc[g].append(vz(act(O2)).mean()-b)
    O2 = np.tile(T,(100,1)); acc['all'].append(vz(act(O2)).mean()-b)
print('mean target hover command %.5f ; twin (train) %.5f' % (np.mean(acc['base']), np.mean(acc['twin'])))
for g in list(groups)+['all']:
    print('  substitute %-15s -> delta vz %+.5f (sd %.5f)' % (g, np.mean(acc[g]), np.std(acc[g])))
# the height/posture group split: eef z & cube z only vs joints only
acc2 = {'eef+cube z':[], 'joints':[], 'cube_xy+eef_xy':[]}
for i in pairs:
    O = otg[i,-100:,:]; T = otr[i,-100:,:].mean(0); b = vz(act(O)).mean()
    O2=O.copy(); O2[:,[2,47]]=T[[2,47]]; acc2['eef+cube z'].append(vz(act(O2)).mean()-b)
    O2=O.copy(); O2[:,10:31]=T[10:31]; acc2['joints'].append(vz(act(O2)).mean()-b)
    O2=O.copy(); O2[:,[0,1,45,46]]=T[[0,1,45,46]]; acc2['cube_xy+eef_xy'].append(vz(act(O2)).mean()-b)
for g,v in acc2.items(): print('  substitute %-15s -> delta vz %+.5f (sd %.5f)' % (g, np.mean(v), np.std(v)))
# how different are the postures? joint pos difference target-train hover (mean over pairs)
dj = np.array([otg[i,-100:,10:17].mean(0)-otr[i,-100:,10:17].mean(0) for i in pairs])
print('joint pos diff (target-train) mean:', dj.mean(0).round(4))
print('eef xyz diff:', np.array([otg[i,-100:,45:48].mean(0)-otr[i,-100:,45:48].mean(0) for i in pairs]).mean(0).round(4))
print('eef_quat target vs train:', otg[pairs,-1,48:52].mean(0).round(3), otr[pairs,-1,48:52].mean(0).round(3))
```