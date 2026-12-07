HYPOTHESIS: the target's handle-position observation carries a fixed world-frame +1.0 cm x bias plus ~3 mm i.i.d. noise; the bias shifts the policy's finger-opening point 1 cm toward the lever tip, causing finger–lever collisions and jams (bias effect on actions is 3–4× the noise effect).

The bias is +0.0100 m in world x in all 20 episodes, from the start to the end of the episodes (late-episode offsets 0.009–0.015 while the handle is turned, consistent given door motion), and is uncorrelated with door yaw (slope −3e−5 vs 0.01 expected for a door-frame geometric shift), so it is a sensor offset, not a changed door. The forward-pass sensitivity on clean training observations shows the bias alone perturbs the actions by RMS 0.05–0.19 (largest on a3 and the gripper a7), the 3 mm noise by only 0.013–0.048. I will now check whether the noise in handle_pos (3–5) and handle_to_eef_pos (10–12) is the same realisation (then nothing can be averaged) and test the input-offset edit: b0 ← b0 − (0.01/std_c)·W0[:,c] for c∈{3,10}. Offline check: the edited policy on clean training obs shifted by +1 cm must reproduce the original policy's clean actions exactly; on the target observations during the pre-divergence window (t<25) the edited policy's actions should be closer to the training actions of the matched episode than the recorded target actions are.

```python
# is the noise in handle_pos identical to that in handle_to_eef_pos?
res = o_tg[:,:,F['handle_to_eef_pos']] - (o_tg[:,:,F['handle_pos']] - o_tg[:,:,F['eef_pos']])
print("max |h2e - (handle - eef)| target:", np.abs(res).max(), " train:", np.abs(o_tr[:,:,F['handle_to_eef_pos']] - (o_tr[:,:,F['handle_pos']] - o_tr[:,:,F['eef_pos']])).max())
# build bias-compensation edit
W0 = load_original('W0'); b0 = load_original('b0')
shift = np.zeros(64); shift[3] = -0.01; shift[10] = -0.01   # subtract the bias from the raw observation
b0_new = b0 + W0 @ (shift/std)
Wc = dict(W); Wc['b0'] = b0_new
# check 1: exact equivalence on biased training obs
a_edit_on_biased = policy_act(Wc, Ob)
print("check1 max |edited(biased obs) - original(clean obs)|:", np.abs(a_edit_on_biased - a_clean).max())
# check 2: pre-divergence window on target obs
T=25
a_tr_rec = tr['actions'][:20,:T]; a_tg_rec = tg['actions'][:,:T]
a_tg_edit = policy_act(Wc, o_tg[:,:T].reshape(-1,64)).reshape(20,T,8)
a_tg_orig = policy_act(W, o_tg[:,:T].reshape(-1,64)).reshape(20,T,8)
print("sanity: recorded target actions == original policy on target obs:", np.abs(a_tg_orig-a_tg_rec).max())
print("RMS diff to training actions, original:", np.sqrt(((a_tg_rec-a_tr_rec)**2).mean((0,1))).round(3))
print("RMS diff to training actions, edited  :", np.sqrt(((a_tg_edit-a_tr_rec)**2).mean((0,1))).round(3))
# also the state drift: training obs vs target obs in this window (eef pos) to confirm states are comparable
print("eef pos RMS difference train vs target t<25:", np.sqrt(((o_tr[:,:T,F['eef_pos']]-o_tg[:,:T,F['eef_pos']])**2).mean()).round(4))
```