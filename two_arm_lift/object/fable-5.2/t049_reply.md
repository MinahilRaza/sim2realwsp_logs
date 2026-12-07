HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's timed, saturated shoulder descent then lands the open gripper on the rim or bar top before it is horizontally aligned and stalls there, and its absolute hold height leaves a thinner lift margin.

Run 48 gave three findings on the recorded target states. In stalled states the delay edit takes the shoulder command from a steady push (+1 to +3) to roughly zero (-0.9 to +0.9), so it mostly stops the pressing but does not reliably lift the gripper off; prevention must do the work. In episodes where the robot is grasping, lifting or holding, A changes the shoulder command by 0.2 or less. Component B shifts the hold shoulder command by about -0.5 to -0.8, the intended "pot reads 2.8 cm too low, so lift higher" effect. The open robustness question is the strength window: in run 40, x1.15 looked worse partly because 16% of robot0 cases had not come down within the 150-step horizon. If those cases come down cleanly later (the episode has 500 steps and the lift needs about 60), then erring on the strong side is safe and the window is wide. I need the predictor driver from run 40 for this, so this run prints the source of the remaining helpers (`orig_fn`, `virt_fn`, `sfn`, `fn`, `path_summary`, `intended`, `teacher_obs`) and the shapes of the stored start states and predictions.

```python
for n in ['orig_fn','virt_fn','sfn','fn','fb_fn','fb2_fn','path_summary','intended','teacher_obs','tips_local','solid_sd','virt_progress','scaled_shoulder','vert_scaled','prop_variant','stretch_params']:
    if n in globals() and callable(globals()[n]):
        try: s = inspect.getsource(globals()[n])
        except Exception as ex: s = f'<no source: {ex}>'
        print(f'===== {n} =====\n{s[:1100]}\n')
for n in ['o0','ov0','ov_tg','P_tg','P_tr','P_ab','P_abt','P_At','P_b','P_bt','P_c','P_e','P_f','P_p','P_q','P_s','P_s2','P_v','P_v5','P_x','A_ab','A_At','init_T','N_STEPS','OMH','EPI','S_B','REL_HOME_TG','Xtr','allobs']:
    if n in globals():
        v_ = globals()[n]
        print(n, type(v_).__name__, getattr(v_, 'shape', None) if hasattr(v_, 'shape') else (list(v_.keys()) if isinstance(v_, dict) else v_))
```