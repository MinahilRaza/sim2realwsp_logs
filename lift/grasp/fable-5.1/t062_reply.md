HYPOTHESIS: The target's rigid contacts (fingers stop at the cube surface instead of sinking in as in training) break the sloppy learned grasps: diagonal/off-centre grasps pop out or wedge, leaving the network in unseen input states (asymmetric fingers, cube on its side) where it stops acting, and even clean holds carry the cube ~1 cm lower with slow slip, eroding the success margin.

The flip analysis shows the eef_z −2 cm shift is benign: no flips far from the cube (0.02%), the 4.5% flips in the closing window just advance closing by about one step, hold-phase flips occur only where the original gripper command was already ≈0 (median |a7| 0.005, max 0.04) and net toward more closing (1.0% neg→pos vs 0.3% pos→neg), and recovery flips are 0.3%. Against that it buys ≈+4.5 mm of hold height (restoring the training-like margin that the target's extra slip removes). I therefore save Edit C (b0 += W0[:,47]·(−0.02)/σ47, i.e. the network treats its grip site as 2 cm lower, matching where the cube actually hangs in the target), verify numerically that it equals shifting the eef_z observation, keep a copy in /work/best_3 and record everything in the notes. Next I will run a consolidated validation of A+B+C against all recorded data (per-phase action changes, the three stuck episodes, and training behaviour) and then consider whether any remaining budget should go to the diagonal-grasp recovery path.

```python
b0c=load('b0')+load('W0')[:,47]*(-0.02/std[47])
save_edit('b0',b0c); W=current_weights()
# numerical check: new net on raw obs == A+B net on obs with eef_z shifted by -2cm
WAB=dict(W); WAB['b0']=load_original('b0'); 
# rebuild A+B b0 from scratch for the check (A changes only W0; B changes W0 cols 56,57 and b0)
W0A=load_original('W0').copy(); W0A[:,3]=0; W0A[:,4]=0
W0AB,b0AB=symmetrise_pair(W0A,load_original('b0'),56,57)
print("W0 saved == A+B W0:",np.abs(load('W0')-W0AB).max(), " b0 saved - b0AB == W0[:,47]*(-0.02/std):",np.abs((load('b0')-b0AB)-W0AB[:,47]*(-0.02/std[47])).max())
o=np.concatenate([otr[5,80:120],otg[1,200:240]]); sh=o.copy(); sh[:,47]-=0.02
print("check: edited(raw) vs A+B(shifted obs) max|diff| =",np.abs(policy_act(W,o)-policy_act({'W0':W0AB,'b0':b0AB,'W1':load('W1'),'b1':load('b1'),'W2':load('W2'),'b2':load('b2')},sh)).max())
shutil.rmtree('/work/best_3',ignore_errors=True); shutil.copytree('/work/edited','/work/best_3')
with open('/work/notes.md','a') as f:
    f.write("""
## Runs 48-61: reach precision & hold height
- Contact offset = f(cube pos): off_x=0.44*cube_x-4.6, off_y=0.34*cube_y+2.1 (R2 .59/.80): under-gained reach (alpha_x~0.28 const, alpha_y 0.53->0.72), x via sweep+closing time. Gripper responds 2 steps after a7>0 (no slow ramp; ~4mm/step).
- Levers tested & rejected: perceived-cube shift (-4.5mm x): t_close only -1 step, 1.4% a7 flips; g2c gain scaling: premature closing; g2c_z shift: descent unaffected (dead); joint-cue virtual-lower-arm: lateral approach disturbance 0.18-0.27 mm/step, recovery flips 6-9%; wrist alignment infeasible.
- Hold margin: target final cube z 0.843/0.844 in 2/17 (train min 0.850); cube hangs ~1cm below grip site (grasp high) + slips ~5mm in target; eef held 0.8616 vs 0.8651. Height regulation gains (mm/step per cm): total 0.33, joints 0.22, eef_z 0.075, cube_z 0.04.
## EDIT C (saved run 61): b0 += W0[:,47]*(-0.02/std47) = eef_z read 2cm lower -> implied hold rise +4.5mm; a7 flips: approach-far 0.02%, closing window 4.5% (closing ~1 step earlier), hold flips only at |a7|<0.04 chatter (net toward closing), recovery 0.3%. Copy A+B+C in /work/best_3 (A+B in best_2, A in best_1).
""")
print(edited())
```