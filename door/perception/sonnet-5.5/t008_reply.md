HYPOTHESIS: The handle_pos sensor in the target carries a constant world-frame bias of +0.0098 m in x (it does not rotate with the door) plus 2.8 mm white noise per axis. The bias drives the action errors the policy makes, since it moves the actions by 0.07 to 0.14 on joint 3 and the gripper, while the noise is a smaller effect (rms 0.01 to 0.04).

The hinge check supports a world-frame sensor bias. The target-minus-train handle offset stays at (0.010, 0, 0) with 0.2 to 0.6 mm standard error for hinge angles from 0 to 0.45 rad. A physical displacement in the door frame would have rotated and given about 4 mm of y at 0.4 rad. The arm dynamics slopes match for most joints (joints 0, 5 and 6 differ, which I put down to different contact states and will check on early steps). The sensitivity test shows the bias moves actions much more than the noise does. Next I'll reconstruct the "clean" target observations for the pre-contact steps, using the matched training episode's static handle position. That gives an offline target for the edit: edited(target obs) should equal original(clean obs). I'll also check where the eef stalls in the failing target episodes relative to the true handle.

```python
# Reconstruct clean handle for pre-contact target steps using the matched train episode's static handle position
hp0 = hp_tr[:,0]                      # [20,3] true static handle pos (train, before contact)
def clean_target_obs(e, t):
    o = O_tg[e,t].copy()
    o[idx_hp] = hp0[e]
    o[idx_h2e] = hp0[e] - O_tg[e,t,OBS_FIELDS['eef_pos']]
    return o
# pre-contact steps: t < first handle motion in BOTH train and target (handle truly static in target)
pre = [(e,t) for e in range(20) for t in range(0, min(i_tg[e], i_tr[e])-1)]
print('n pre-contact samples', len(pre))
Ot = np.array([O_tg[e,t] for e,t in pre]); Oc = np.array([clean_target_obs(e,t) for e,t in pre])
Wo = current_weights()
a_noisy = policy_act(Wo, Ot); a_clean = policy_act(Wo, Oc)
err = a_noisy - a_clean
print('ORIGINAL policy: rms(action(target obs) - action(clean obs)) per dim', np.sqrt((err**2).mean(0)).round(3))
print('   mean err', err.mean(0).round(3))
# check the noise/bias on those samples
dn = Ot[:,idx_hp]-Oc[:,idx_hp]; print('bias on these samples', dn.mean(0).round(4), 'std', dn.std(0).round(4))
# also: which phases? action in target vs matched training action, steps 0-4 (identical states except handle obs)
print('target-train action diff first 3 steps, rms per dim', np.sqrt(((A_tg[:,:3]-A_tr[:,:3])**2).mean((0,1))).round(3))
# stalled failing episodes: true handle-to-eef over time (clean handle from matched train ep, valid while handle unturned)
for e in [5,7,9,11,12,19]:
    hq = f(O_tg,'handle_qpos')[e,:,0]
    ts = [50,100,200,300,450]
    s = ' | '.join(f't{t}: h2e_true={np.round(hp0[e]-O_tg[e,t,OBS_FIELDS["eef_pos"]],3)} hq={hq[t]:.2f} grip={O_tg[e,t,60]:.3f}' for t in ts)
    print('ep',e,'succ_train',int(tr['success'][e]),'|',s)
```