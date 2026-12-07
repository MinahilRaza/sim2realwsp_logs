HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm world-frame bias plus σ≈3 mm Gaussian white noise to the carton-position observation; the policy reads the carton mainly through the gripper-frame milk_to_eef_pos, so the hand descends ~2 cm off the true carton, knocks or pushes it, and the grasp fails or comes too late.

Fix A2 is saved; it makes the hidden activations of the policy on target observations match those of the original policy on true observations (mean |Δh0| 0.0014 vs 0.041 before). Remaining checks on the assumption that the perturbation is a *constant* bias: I verify it also holds late in the episode (carton z at rest in the compartment at the end of successful target episodes vs training, and carry-phase relative offsets after removing R^T b vs training), since my notes so far established constancy only over steps 5–45. If the late-episode bias matches, the fix applies through the whole task; otherwise I would need a phase-dependent correction.

```python
# late-episode z: carton resting in compartment at the end (successes)
suc_tg = tg['success'].astype(bool); suc_tr = tr['success'].astype(bool)
z_end_tg = Otg[suc_tg][:,-50:,9]; z_end_tr = O[suc_tr][:,-50:,9]
print('end-of-episode carton z: train mean', z_end_tr.mean(), 'std', z_end_tr.std(), '| target mean', z_end_tg.mean(), 'per-step std', z_end_tg.std(), '-> z bias late', z_end_tg.mean()-z_end_tr.mean())
# late x,y: true resting x,y unknown, but compare relative-to-eef at the moment of release? use carry-phase rel minus R^T b vs train rel
def carry_rel(Ob, ph, debias_):
    out=[]
    for i in range(Ob.shape[0]):
        mk = ph[i,:,3]
        if mk.sum()<5: continue
        r = Ob[i,mk,0:3] - (gframe_bias(Ob[i,mk]) if debias_ else 0)
        out.append(r.mean(0))
    return np.array(out)
ctr = carry_rel(O, ph_tr, False); ctg = carry_rel(Otg, ph_tg, True)
print('carry-phase rel (gripper frame) train mean', ctr.mean(0), 'std', ctr.std(0), ' n', len(ctr))
print('carry-phase rel target after removing R^T b: mean', ctg.mean(0), 'std', ctg.std(0), ' n', len(ctg), ' (diff', ctg.mean(0)-ctr.mean(0),', SE~', ctr.std(0)/np.sqrt(len(ctg)),')')
# also world-frame: milk_pos - eef_pos during carry, target minus b vs train
def carry_world(Ob, ph, debias_):
    out=[]
    for i in range(Ob.shape[0]):
        mk=ph[i,:,3]
        if mk.sum()<5: continue
        out.append((Ob[i,mk,7:10]-Ob[i,mk,49:52]-(b if debias_ else 0)).mean(0))
    return np.array(out)
wtr=carry_world(O,ph_tr,False); wtg=carry_world(Otg,ph_tg,True)
print('carry world offset train', wtr.mean(0), '| target-b', wtg.mean(0), ' diff', wtg.mean(0)-wtr.mean(0))
```