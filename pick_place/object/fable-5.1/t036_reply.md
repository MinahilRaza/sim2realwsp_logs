HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy closes the gripper on its plunge trigger regardless of the hand's gripper-frame height above the carton, so on the shorter carton the fingers close at its top edge; the saved veto (no closing while rel z > 4.0 cm with open fingers) makes contact land at ~2-3.5 cm in both environments.

With fingers open the edited policy still commands descent in 88-97% of plunge-like states at every height between 0.04 and 0.09 (−2.6 to −3.6 mm/step), identical to the original's joint commands, and the gate blocks the close exactly above 0.04 and allows it below, so the hand should sink to the threshold and then close. For a fair comparison with an "own-computation" alternative, I now quantify fix C: amplifying the policy's existing rel-z pathway by scaling W0[:,2] on the units most driven by rel z (gain 3-8), measuring the close delay on target plunges (fingers open), the change in joint commands, and the hold open fraction; I expect it to need gains that distort the hidden units and still not condition the close sharply on height.

```python
relz_units = np.argsort(-share)[:12]
print('fix C: scale W0[u,2] for the 12 most rel-z-driven units', relz_units)
for s in [3.0, 5.0, 8.0]:
    WC = {k: load_original(k).copy() for k in NAMES}
    # scale around the training mean so that the mean input (x2=0) is unaffected: only slope changes
    WC['W0'][relz_units, 2] *= s
    aC = policy_act(WC, Oall); dC = np.abs(aC - a_base)
    # target plunge close (fingers open)
    rzc = []
    for e, tc in sorted(tc_tg.items()):
        o = TG['obs'][e]; seg = fingers_open(o[tc:tc+26]); aa = policy_act(WC, seg); kk = np.where(aa[:,7]>0)[0]
        rzc.append(round(float(o[tc+kk[0],2]),3) if len(kk) else None)
    aHC = policy_act(WC, Hold_obs)
    dzC, _ = cmd_dz_batch(WC, allS[(allS[:,2]>0.04)&(allS[:,2]<0.07)]); 
    print(f'  gain {s}: joint |delta| mean {dC[relevant][:,:7].mean():.3f} max {dC[:,:7].max():.2f}; hold open frac {(aHC[:,7]<0).mean():.3f}; plunge(fingers open, relz .04-.07) dz {1000*dzC[:,2].mean():+.2f} mm; target close rel z: {rzc}')
```