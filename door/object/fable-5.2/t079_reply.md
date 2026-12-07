HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The ramp is cheap in the later phases: with a fixed mean door normal the ramp term deviates from the full shift by only +0.2, -0.7, -0.7 and -1.4 mm on average in the turn, release, pull and hold phases (range -3.3 to +2.3 mm), and at the finger crossing it gives 42.9 mm (41.9-44.1), about 2 mm less than the full shift, which is on the safe side for the tight passage around the tip. I will now build the ramped variant V7 (same injection matrix G as V4; the shift map gets one extra term on handle_to_eef) and compare it with V4 on three things. First, on the recorded states of the first steps, V7 should reproduce the original actions almost exactly, whereas V4 does not. Second, how V7's commands and gripper develop along the recorded reach. Third, because the ramp makes the virtual joint positions drift relative to the true ones during the reach while the velocity inputs are untouched, I check how sensitive the policy's actions are to a velocity mismatch of that size; if the sensitivity is small the mismatch can be ignored.

```python
# V7: ramped shift. Delta_new = L4 obs + c4 + (0.045/D) * lbar * (nbar . h2e - d0)
L7 = L4.copy(); c7 = c4.copy()
L7[:, 10:13] += (0.045 / D_RAMP) * np.outer(lbar, nbar); c7 = c7 - (0.045 / D_RAMP) * (D0_MM / 1e3) * lbar
W_V7 = build_from(G_V4, L7, c7)
# (a) early recorded states (shared by both environments before contact): actions of orig / V4 / V7
Oe = obs_trn[:, :46].reshape(-1, 64).astype(np.float64); le = LEV[:, :46].reshape(-1, 3); ne = NRM[:, :46].reshape(-1, 3); ue = np.cross(le, ne)
v_o, a_o = cmd_local(Worig, Oe, le, ne, ue); v_4, a_4 = cmd_local(W_V4, Oe, le, ne, ue); v_7, a_7 = cmd_local(W_V7, Oe, le, ne, ue)
R_ = lambda x: x.reshape(100, 46, -1)
d7 = (Oe @ L7.T + c7); d4 = (Oe @ L4.T + c4)
print("recorded early states (original trajectory). t | virtual outward displacement (mm): V4, V7 | action rms diff vs orig: V4, V7 | along-lever cmd (mm/step): orig, V4, V7 | gripper cmd: orig, V4, V7")
for t_ in [0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45]:
    sl_ = (slice(None), t_)
    disp4 = -(R_(d4)[:, t_] * R_(le)[:, t_]).sum(1) * 1e3; disp7 = -(R_(d7)[:, t_] * R_(le)[:, t_]).sum(1) * 1e3
    rms4 = np.sqrt(((R_(a_4)[:, t_, :7] - R_(a_o)[:, t_, :7]) ** 2).mean()); rms7 = np.sqrt(((R_(a_7)[:, t_, :7] - R_(a_o)[:, t_, :7]) ** 2).mean())
    print(f"  t={t_:2d} | {disp4.mean():5.1f} {disp7.mean():5.1f} (sd {disp7.std():4.1f}) | {rms4:.3f} {rms7:.3f} | {R_(v_o)[:, t_, 0].mean():+6.1f} {R_(v_4)[:, t_, 0].mean():+6.1f} {R_(v_7)[:, t_, 0].mean():+6.1f} | {R_(a_o)[:, t_, 7].mean():+.2f} {R_(a_4)[:, t_, 7].mean():+.2f} {R_(a_7)[:, t_, 7].mean():+.2f}")
# (c) sensitivity of the original policy to a joint-velocity mismatch of the size produced by the ramp: dq_virtual/dt - dq_true/dt = -A * dDelta/dt
print("\nvelocity-mismatch sensitivity (original policy, reach/approach states): action change when joint_vel obs is offset by the ramp-induced mismatch")
for t_ in [5, 10, 20, 30, 40]:
    O_ = obs_trn[suc_tr, t_].astype(np.float64); O_next = obs_trn[suc_tr, t_ + 1].astype(np.float64)
    dD = ((O_next @ L7.T + c7) - (O_ @ L7.T + c7)) - ((O_next @ L4.T + c4) - (O_ @ L4.T + c4))       # ramp-induced change of Delta per step (m)
    dqv = -(dD @ A_v4.T) / 0.05                                                                    # rad/s mismatch of virtual joint velocity
    O_p = O_.copy(); O_p[:, 35:42] += dqv
    a0_ = policy_act(Worig, O_); a1_ = policy_act(Worig, O_p)
    print(f"  t={t_:2d}: |dDelta| {np.linalg.norm(dD,axis=1).mean()*1e3:4.2f} mm/step | velocity mismatch per joint (rad/s) {np.round(np.abs(dqv).mean(0),3)} (typical |qdot| {np.round(np.abs(O_[:,35:42]).mean(0),3)}) | action change rms {np.sqrt(((a1_-a0_)[:, :7]**2).mean()):.3f}, max {np.abs((a1_-a0_)[:, :7]).max():.3f}, grip {np.abs(a1_[:,7]-a0_[:,7]).mean():.3f}")
```