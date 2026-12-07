HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower); the policy closes its fingers on a timed, velocity-driven schedule with almost no dependence on hand height relative to the carton, so on the short carton it clamps the gable; the repair must make the close decision respect the carton top.

The wrist rotation is not a concern: joint 6 drifts only about 0.006 rad per step during the aligned descent (0.20 rad over the longest recorded 35-step delay), target successes span joint-6 values of 1.23-1.55 at contact, and training success shows no dependence on finger orientation relative to the carton faces. I will now save the gate edit as the current best, keep a copy, and write the notes. The offline check it should pass, stated in advance: after saving, the loaded weights must reproduce the candidate's behaviour — close fraction on displaced open-finger target states about 0 above 4.5 cm, about 0.5 at 4.0 cm and original at 3.5 cm and below; holding and lifted states unchanged; all ten recorded gable closings suppressed.

```python
orig32 = {n: load_original(n) for n in NAMES}
print('dtypes', {n: orig32[n].dtype for n in NAMES})
for n in NAMES:
    arr = CF[n].astype(orig32[n].dtype)
    if not np.array_equal(arr, orig32[n]):
        save_edit(n, arr); print('saved', n, 'changed entries:', int((arr != orig32[n]).sum()))
print('edited tensors:', edited())
Wcur = current_weights()
# re-check from the saved weights
for nm_env, X in [('TARGET carton', Atg), ('TRAIN carton', Atr)]:
    gc = gate_curve({n: Wcur[n].astype(np.float64) for n in NAMES}, X, hs)
    print(nm_env, 'saved-edit close frac vs height', dict(zip(hs, gc[:, 0].round(2))))
o_sv = raw_out(Wcur, obs_tg.reshape(-1, 64)).reshape(20, 500, 8)
supp = []
for e in range(20):
    r = contact_stats(obs_tg, act_tg, e); tc = int(r[0]); f = final_close_start(obs_tg, act_tg, e); fs = np.arange(f[0], tc + 1)
    supp.append((int(seeds[e]), int(tg['success'][e]), round(float(f[2]), 3), int((o_or[e, fs, 7] > 0).sum()), int((o_sv[e, fs, 7] > 0).sum())))
print('seed, success, start height of final closing, close steps orig, close steps edited:'); print(supp)
os.makedirs('/work/best_1', exist_ok=True)
for fn in os.listdir('/work/edited'):
    shutil.copy(os.path.join('/work/edited', fn), '/work/best_1/')
print('copied to /work/best_1:', os.listdir('/work/best_1'))
notes = """# Notes (run 33)
## Diagnosis
- Target env: carton is shorter. Resting carton origin z 0.862 (train 0.881); initial z 0.8595 (train 0.885). Top ~0.057 above origin (train 0.075). Finger gap in grasp slightly smaller.
- Arm, observations, actions identical (matched seeds identical until first contact; FK from remembered DH params fits eef_pos to 0.4 mm, base (-0.5,-0.1,0.912), tool 0.203).
- Policy grasp = timed, velocity-coded macro: align (rel_x ~ -0.04) -> close fingers while still descending -> clamped carton on floor blocks descent -> joint_vel drop -> clamp + lift (patching joint_vel alone flips lift/clamp).
- Close command has almost no height dependence: consistent +-2 cm hand displacement changes gripper raw output by ~0.1; arm keeps descending (cmd dz -11 mm/step) at all heights when not clamped.
- Target outcomes separate by grip-site height above carton origin at first contact: successes 0.028-0.039 (10/10), failures 0.044-0.058 (10/10). Start of final closing: successes 0.029-0.045, failures 0.051-0.079. Train contact 0.056+-0.010 (fine for tall carton).
## Candidates compared (offline)
- A re-referencing bias shift (hand +3.8 cm, carton +1.9 cm): close fraction unchanged at all heights (0.61-0.68) -> useless.
- B gain k=6 on rel_z reading: soft gate (0.14 at 9 cm, 0.64 at 4.5 cm), size-blind, arm actions after placement change by 0.65-0.71 -> rejected.
- E bias -1 on gripper output: weakens hold (target hold close frac 0.88->0.49) -> rejected.
- C size-aware close gate (SAVED, /work/best_1): h0 unit 229 = tanh(250*(eef_z - top_z + 0.0114)), top_z = 0.8 + 1.926*(milk_z-0.8); h1 unit 190 = tanh(1.5*(1+h0_229)); W2[7,190] = -6; old contributions of both units mean-ablated into b1, b2.
  Target carton close frac: 0 above 4.5 cm, 0.46 at 4.0, original <=3.5 cm. Train carton: 0.06 at 6 cm, 0.52 at 5.5, original <=5 cm. Hold/lifted unchanged (<2% flips). Hover after place: gripper stays open; equilibrium shift <1 cm.
"""
open('/work/notes.md', 'w').write(notes); print('notes written')
```