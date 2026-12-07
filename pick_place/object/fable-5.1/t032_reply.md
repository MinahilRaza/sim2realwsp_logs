HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy closes the gripper on its plunge trigger regardless of the hand's gripper-frame height above the carton, so on the shorter carton the fingers close at its top edge; a veto on *starting* to close while rel z > 4.0 cm (released once the fingers have begun closing) makes contact land at ~2.5-3.7 cm in both environments.

The recorded-trajectory check of the gated veto is confounded: on the recorded plunges the fingers did close, so the gate opens 2-4 steps after tc; in the edited closed loop the fingers would still be open. I therefore evaluate the comparator on counterfactual plunge states with the fingers held open, and I reduce the gate gain to k = 3 (so fingers at 0.038 shift the threshold only to 0.046, while one step of closing, 2.7 mm, commits the close). Checks: (a) on target and training plunge trajectories with the fingers forced open, the first step where the edited policy commands close and the rel z / world height there; (b) how many training episodes ever reach rel z < 0.04 on the recorded trajectory before lifting (where they do not, the edited policy must keep plunging — the open-finger plunge test showed a −2.4 mm/step median descent); (c) holds with fingers closed: no change in the grip sign.

```python
WA3 = build_fixA2(alpha=50.0, beta=2.0, C=6.0, thr=0.040, k=3.0)
def fingers_open(Oin):
    Op = Oin.copy(); Op[:,60] = 0.040; Op[:,61] = -0.040; Op[:,62:64] = 0; return Op
print('TARGET plunges, fingers forced open: tc, edited close step, rel z there, eefz-top (world), lowest rel z reached on recorded traj within tc..tc+25')
for e, tc in sorted(tc_tg.items()):
    o = TG['obs'][e]; seg = fingers_open(o[tc:tc+26]); aa = policy_act(WA3, seg); kk = np.where(aa[:,7] > 0)[0]
    t = tc + kk[0] if len(kk) else -1
    s = f'close@{t} relz={o[t,2]:.3f} eefz-top={o[t,51]-o[t,9]-0.0624:+.3f}' if t>=0 else 'no close within 25 steps'
    print(f'  ep{e:2d} seed{seeds[e]:2d} (orig {"S" if TG["success"][e] else "F"}): tc={tc} {s}; min relz on traj {o[tc:tc+26,2].min():.3f}')
print('\nTRAIN plunges, fingers forced open: delay distribution of edited close (steps after tc), and fraction reaching close within 25 steps on recorded traj')
delays = []; nores = 0; relz_close = []
for e, tc in sorted(tc_of.items()):
    o = TR['obs'][e]; seg = fingers_open(o[tc:tc+26]); aa = policy_act(WA3, seg); kk = np.where(aa[:,7] > 0)[0]
    if len(kk): delays.append(kk[0]); relz_close.append(o[tc+kk[0],2])
    else: nores += 1
print('  close within 25 steps: %d of %d; delays pct 10/50/90: %s; rel z at close pct 10/50/90: %s' % (len(delays), len(tc_of), np.percentile(delays,[10,50,90]).round(1), np.percentile(relz_close,[10,50,90]).round(3)))
print('  training episodes where recorded trajectory never goes below rel z 0.04 before lift:', nores)
# hold check with fingers closed, train+target
aH3 = policy_act(WA3, Hold_obs); aH0 = policy_act(W, Hold_obs)
print('\nHOLD (train, fingers closed): frac a7<0 orig %.3f edited %.3f; max |delta a7| %.3f' % ((aH0[:,7]<0).mean(), (aH3[:,7]<0).mean(), np.abs(aH3[:,7]-aH0[:,7]).max()))
tg_hold = np.concatenate([TG['obs'][e][np.where(TG['phases'][e][:,1] & ~TG['phases'][e][:,4])[0]] for e in range(20) if TG['phase_first_step'][e][1]>0])
aH3t = policy_act(WA3, tg_hold); aH0t = policy_act(W, tg_hold)
print('HOLD (target): frac a7<0 orig %.3f edited %.3f' % ((aH0t[:,7]<0).mean(), (aH3t[:,7]<0).mean()))
# release/place: steps after back_off in train: fraction a7<0 (open) orig vs edited
rel_obs = np.concatenate([TR['obs'][e][TR['phase_first_step'][e][5]:TR['phase_first_step'][e][5]+40] for e in range(100) if TR['phase_first_step'][e][5]>0])
print('after release (40 steps): frac a7<0 orig %.3f edited %.3f' % ((policy_act(W,rel_obs)[:,7]<0).mean(), (policy_act(WA3,rel_obs)[:,7]<0).mean()))
```