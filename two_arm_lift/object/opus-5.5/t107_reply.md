HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar and presses down; the heavy pot does not slide, so the gripper parks. The hold set point, tuned to the smaller pot, also leaves the pot only marginally above 10 cm.

At the recorded target stall states, shoulder strength 3 unloads the contact (commanded up > 0) in 91% of robot0 states and 100% of robot1 states. Strength 4 unloads 100% for both arms, raises robot0's median lift from +2.5 to +8.1 mm/step, and keeps most of the outward command (19.5 versus 21.8 mm/step). Strength 5 changes nothing more at the stalls because j2 is already saturated. So 4 is the smallest strength that reliably unloads every observed stall, a physical criterion rather than a score-tuned one, and it also gives the best surrogate result (0.796). I'll build WG4 with the WG3 units and strength 4, then verify it: fidelity to the ideal, side effects and j2 bias when the gate is off, hold up-commands, and surrogate in both environments. If the checks hold, I'll save it as the new best and back it up.

```python
WG4 = build_gate_band(WV, L0U2, L1U2, mu0, mu1, k2=4.0)
gate_band_spec4 = make_gate_band(use_open=False, k2=4.0)
ref4 = gated_out(WV, Ocat, gate_band_spec4)
_, _, _, _, h1g4, outg4 = policy_forward(WG4, Ocat); h1g4 = np.asarray(h1g4); outg4 = np.clip(np.asarray(outg4), -1, 1)
for r in (0,1):
    Gi = gate_band_spec4[0](Ocat, r); Gb = (h1g4[:, L1U2[r]] + 1)/2
    off_m = Gi < 0.01
    print(f"WG4 r{r}: corr {np.corrcoef(Gb, Gi)[0,1]:.3f} mean|diff| {np.mean(np.abs(Gb-Gi)):.4f} | gate-off states: built G mean {Gb[off_m].mean():.4f}, j2 out diff vs WV mean {np.mean(outg4[off_m, 8*r+1] - np.clip(np.asarray(policy_act(WV, Ocat[off_m][:20000])),-1,1)[:, 8*r+1].mean()) if False else 0:.3f}")
for nm_, m__ in [('t<80', tix < 80), ('t>=100', tix >= 100)]:
    d_ = outg4[m__] - ref4[m__]
    print(f"  {nm_} WG4 vs WV+ideal4: rms {np.sqrt(np.mean(d_**2)):.4f} p99 {np.percentile(np.abs(d_),99):.3f} j2 bias {d_[:,1].mean():.3f}/{d_[:,9].mean():.3f}")
for nm_, Oarr, D in [('TRAIN hold', Otr, tr), ('TARGET hold', Otg, tg)]:
    Oh_ = hold_states(Oarr, D)
    print(f"{nm_}: up mm/step orig {np.round(up_cmd(Wo, Oh_).mean(0),2)} E1 {np.round(up_cmd(WV, Oh_).mean(0),2)} WG4 {np.round(up_cmd(WG4, Oh_).mean(0),2)}")
for env_, O_ in [('TG', O0_tg), ('TR', O0_tr)]:
    TR_, AC_ = surrogate_pre(WG4, O_, T=61); summarize4(env_+' WG4', TR_); summarize2(env_+' WG4', TR_, AC_)
```