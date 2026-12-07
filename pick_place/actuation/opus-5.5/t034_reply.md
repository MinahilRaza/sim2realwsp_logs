HYPOTHESIS: The target arm servo is delayed by 2 steps and about half as stiff, so its joint velocities are about 0.7× the training size for the same commands. The policy reads low velocity as "arrived" and closes the gripper early, and the delay turns its fast gripper and joint feedback into oscillations. Recalibrating the velocity reading (×1.4) removes most of the premature closing and oscillation in the loop model.

On recorded states, candidate A keeps the main decisions mostly intact. Closing at the grasp onset goes 0.97 → 0.92 in both environments, and holding while grasped and lifted improves (target 0.85 → 0.90). Opening over the compartment falls 0.92 → 0.82 in target states, as expected, since a hand still moving now reads as faster, so the release may come a little later. Mean joint-action changes are moderate (0.08-0.11), with the largest in the approach. Two failures I haven't explained are the drops after lift in target episodes 13 (lifted 16 cm, dropped near step 230) and 9. Whether the fix must also address the carry phase depends on why these happened: a premature release command, gripper flicker or arm oscillation. So I'll trace a7, finger opening, carton position relative to the compartment and hand speed around those drops. I'll also compute what the original and candidate A would command in those recorded states. If the drops come from a7 going negative before the carton is over the compartment, and A keeps a7 positive there, A also covers this failure.

```python
def drop_trace(e, ts, Wd_list):
    o = obs_tg[e]; f = (o[:,60]-o[:,61])*1000; mp = o[:,7:10]
    sp = np.r_[0, np.linalg.norm(np.diff(o[:,49:52],axis=0),axis=1)]*1000
    acts = [np.clip(fwd_x(Wd, normalize(o)), -1, 1) for Wd in Wd_list]
    for t in ts:
        over = (-0.095<=mp[t,0]<=0.10) and (0.035<=mp[t,1]<=0.28)
        print(f' t{t} milk xyz {np.round(mp[t],3)} over {int(over)} open {f[t]:4.0f} G{int(ph_tg[e,t-1,1])} spd {sp[t]:4.1f} a7 rec {act_tg[e,t,7]:+.2f} | A {acts[1][t,7]:+.2f} | vel|{np.linalg.norm(o[t,35:42]):.2f}')
print('TARGET ep13'); drop_trace(13, range(214, 244, 2), [W, cands['A: vel x1.4']])
print('TARGET ep9'); first_g = tg['phase_first_step'][9,1]; drop_trace(9, range(first_g, first_g+40, 3), [W, cands['A: vel x1.4']])
```