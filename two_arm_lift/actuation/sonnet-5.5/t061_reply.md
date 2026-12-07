HYPOTHESIS: The target robot0 joint impedance controller has about half the damping on joints 0–3 and 5, while wrist joints 4 and 6 lose less. This nearly doubles the low‑frequency gain from action to joint speed. Saturated reach commands overshoot the handle, and the slow joint‑1 loop in the hold oscillates and drops the pot.

The consolidated table separates the candidates clearly; reach deviations are in the target model, the original being 73/78 mm at steps 20/39:

| Candidate | Target reach dev @20 / @39 | Note |
|---|---|---|
| Row scaling only | 56–68 / 51–73 mm | even at s = 0.55, while already deviating by about 20 mm in training |
| Velocity‑input rescaling | 81–86 / 67–72 mm | worse than the original early in the reach |
| Linear damping V1 | 59 / 53 mm | best one‑step match after the reach (8.4 / 6.5 / 2.5 for grasp / lift / hold), but leaves the reach overshoot |
| G1 | 12 / 19 mm (saved weights 9 / 20) | only design that fixes both reach and hold gain |

The saved G1 weights have larger one‑step errors than the functional G1 (hold 5.7 vs 3.8 mrad/s). That gap is the side effect of folding the 15 repurposed units to their means, about 0.03–0.04 in action.

I will now run the same checks on the recorded target states themselves. For each target state, the reference is the next velocity the original policy would have produced in training dynamics from that state. I will compare the original policy, functional G1 and saved G1 under target dynamics, by phase and separately for successful and failed episodes. I will also check that the grippers' close/open decisions (sign and saturation) are preserved.

If G1 reduces the one‑step mismatch in every phase on target states, as it does on training states, and leaves gripper decisions intact, the fix generalises beyond the training distribution. If the mismatch grows on failure states, it is fragile.

```python
vT = Otg_[:,40:47]; Aorig_T = policy_act(Worig, Otg_)
viT = Etr_pj[1,1]*vT + Etr_pj[1,2]*0.05*Aorig_T[:,0:7]
phT = {'reach0-25': ttg<25, 'grasp25-60': (ttg>=25)&(ttg<60), 'lift60-120': (ttg>=60)&(ttg<120), 'hold150+': ttg>=150}
succT = np.repeat(tg['success'].astype(bool), 500)
for name, fn in [('original', lambda o: policy_act(Worig,o)), ('G1 functional', lambda o: gact(o,sG1,cG1,[1],V0c)), ('G1 saved', lambda o: policy_act(Wg1,o))]:
    a_ = fn(Otg_); vc_ = Etg_pj[1,1]*vT + Etg_pj[1,2]*0.05*a_[:,0:7]; E_ = np.abs(vc_-viT).mean(1)*1000
    print('%-14s target states 1step |dv| succ eps %s | fail eps %s' % (name, [round(float(E_[m & succT].mean()),1) for m in phT.values()], [round(float(E_[m & ~succT].mean()),1) for m in phT.values()]))
# gripper decisions
for nm_, Wx in [('G1 saved', Wg1), ('mean-replace only', Wmr)]:
    for D_, O_ in [('train', Otr), ('target', Otg_)]:
        a0_ = policy_act(Worig, O_); a1_ = policy_act(Wx, O_)
        for gi_ in [7, 15]:
            flip = (np.sign(a0_[:,gi_]) != np.sign(a1_[:,gi_])).mean(); big = (np.abs(a1_[:,gi_]-a0_[:,gi_])>0.2).mean()
            print('%-18s %-6s grip%d sign flips %.4f |dgrip|>0.2 %.4f' % (nm_, D_, 0 if gi_==7 else 1, flip, big))
```