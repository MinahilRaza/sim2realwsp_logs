HYPOTHESIS: The target gripper's fingers are weak (force-limited, about 0.05 m/s). During the approach the policy reads the gripper's opening from finger 2 alone. When the weak door-side finger 1 is blocked by the lever, the policy reads "open" and pushes the hand in with about 35 mm of commanded offset, pinning finger 1. The ideal perception is the least-open finger, which during the approach equals finger 1 and in later phases equals the original finger-2 reading.

The phase table separates the two regimes. In turning, pulling and holding, finger 1 is more open than finger 2 in both environments, so the original finger-2 reading is already the least-open finger, and in the target it is closer to training than any substituted reading. Hold-phase finger 2 is -0.0007 in the target versus -0.0071 in training; with α = 0.5 it becomes -0.0202. So the ideal edit is α = 1 during the approach and α = 0 afterwards. Per episode, α = 1 cuts the jam push from +36 to -26 mm in episode 7 and from +33 to +10 mm in episode 16, but only from +38 to +21 mm in episode 5, where finger 1 is stuck half open, and not at all in the open-hand hover of episode 14. A linear input edit can't switch α by phase. Tanh saturation can, though: a layer-0 unit that is driven deep into saturation in the later phases ignores small input changes there. So I'll measure, for each layer-0 unit, how saturated it is in the later phases versus active in the approach. Then I'll check whether the approach-active, later-saturated units carry most of the jam-push effect when substituted together. If they do, restricting the substitution to them is a phase-gated version of the same input fix.

```python
pre0_all = lambda X: X@Wor['W0'].T + Wor['b0']
Xapp = np.concatenate([O.reshape(-1,64)[ph_tr.reshape(-1)==0], Ot.reshape(-1,64)[ph_tg.reshape(-1)==0]])
Xlat = np.concatenate([O.reshape(-1,64)[ph_tr.reshape(-1)>0], Ot.reshape(-1,64)[ph_tg.reshape(-1)>0]])
P_app = pre0_all(np.asarray(normalize(Xapp))); P_lat = pre0_all(np.asarray(normalize(Xlat)))
# the alpha=1 substitution changes unit j preactivation by w61_j * dx, dx = -(q1+q2)/s2 ; compute typical |dx| in later phases
dx_lat = -(Xlat[:,60]+Xlat[:,61])/s2
print('later-phase dx (normalized) pct 5/50/95', np.percentile(dx_lat,[5,50,95]).round(2))
dpre_lat = np.abs(Wor['W0'][:,61])[None,:]*np.abs(dx_lat)[:,None]
# tanh slope-weighted change in later phases (how much h0 would change)
dh_lat = (np.abs(np.tanh(P_lat + np.sign(dx_lat)[:,None]*0 + Wor['W0'][:,61][None,:]*dx_lat[:,None]) - np.tanh(P_lat))).mean(0)
ua['dh_later'] = dh_lat
ua['sat_later'] = (np.abs(P_lat)>2.0).mean(0)
print(ua[['dh_later','sat_later']].describe().round(3))
print('corr(|dpush_jam|, dh_later)', np.corrcoef(-ua.dpush_jam, ua.dh_later)[0,1].round(3))
for thr in [0.005,0.01,0.02]:
    sel = ua.unit[ua.dh_later<thr].values
    Wd=subst_weights(sel,1.0)
    pj = cmd_local_batch(jam_states,act(jam_states,Wd))[:,1].mean()
    print(f'thr {thr}: n units {len(sel)}  jam push {pj:+.1f}mm (orig {push0:+.1f})  later |da| train {np.abs(act(other_tr,Wd)[:,:7]-a_otr0[:,:7]).mean():.4f} target {np.abs(act(other_tg,Wd)[:,:7]-a_otg0[:,:7]).mean():.4f}')
```