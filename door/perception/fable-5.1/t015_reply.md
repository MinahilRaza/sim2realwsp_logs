HYPOTHESIS: the target's handle-position observation carries a fixed world-frame +1.0 cm x bias plus ~3 mm i.i.d. noise; the bias moves the finger-opening point 1 cm toward the lever tip so the door-side finger hits the tip; subtracting the bias at the network input (b0 shift on channels 3 and 10) restores the training behaviour.

Candidate A (exact 1.00 cm compensation on handle_pos x and handle_to_eef x, implemented as b0 += W0·(shift/std)) is saved. The first layer is about equally sensitive to all inputs per normalised unit, and the strongest raw-unit sensitivity is on h2e x/z (1 cm ≈ 1.0 L2 change in the pre-activations), which is exactly where the bias enters. Now the offline check on the target rollouts: at the moments where the original policy decided to open the fingers in the failing/delayed target episodes (eef only ~1.2–1.6 cm beyond the tip), the edited policy should instead output a smaller/negative "open" tendency (a7 larger) and keep driving the eef toward −x (a0 more negative, as the training actions do at matched clearances); I will also check the actions in the stable, well-matched situations (turning/pulling phases of successful target episodes), which should change only slightly.

```python
Wc = current_weights()
A_edit = policy_act(Wc, o_tg.reshape(-1,64)).reshape(20,500,8)
A_orig = tg['actions']
print("RMS action change (edited - recorded) over target, per phase:")
for e in [5,7,9,11,19,0,8,16]:
    to = int(st_tg.set_index('ep').loc[e,'t_fingers_open'])
    w = slice(max(0,to-12), to+1)
    print(f"ep{e} t_open={to}: a7 orig mean {A_orig[e,w,7].mean():+.2f} edit {A_edit[e,w,7].mean():+.2f} | a0 orig {A_orig[e,w,0].mean():+.2f} edit {A_edit[e,w,0].mean():+.2f} | a3 orig {A_orig[e,w,3].mean():+.2f} edit {A_edit[e,w,3].mean():+.2f} | a6 orig {A_orig[e,w,6].mean():+.2f} edit {A_edit[e,w,6].mean():+.2f}")
# matched training episodes: a7/a0 mean in the 12 steps before their own opening
print("training reference (12 steps before opening): a7 mean", np.mean([tr['actions'][e, max(0,int(st_tr.set_index('ep').loc[e,'t_fingers_open'])-12):int(st_tr.set_index('ep').loc[e,'t_fingers_open'])+1,7].mean() for e in range(100)]).round(2),
      " a0 mean", np.mean([tr['actions'][e, max(0,int(st_tr.set_index('ep').loc[e,'t_fingers_open'])-12):int(st_tr.set_index('ep').loc[e,'t_fingers_open'])+1,0].mean() for e in range(100)]).round(2))
# phases for successful target episodes
succ_eps = [e for e in range(20) if tg['success'][e] and df_tg.t_turn[e] < 100]
d = (A_edit-A_orig)
print("successful fast target eps: RMS change t<40", np.sqrt((d[succ_eps,:40]**2).mean((0,1))).round(3))
print("                           RMS change turning (t_turn..t_open)", np.sqrt(np.concatenate([d[e, df_tg.t_turn[e]:df_tg.t_open[e]]**2 for e in succ_eps]).mean(0)).round(3))
print("                           RMS change after open", np.sqrt(np.concatenate([d[e, df_tg.t_open[e]:]**2 for e in succ_eps]).mean(0)).round(3))
```