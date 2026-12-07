HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out and its body is 2.8 cm wider; the policy's approach is one fixed diagonal motion timed for the training geometry, so it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls; at steep positive yaw robot1's learned grasp spot beside the pot body is additionally blocked by the wider body; and the absolute hold height leaves a thinner lift margin.

Run 66 clears the last-descent concern. With the saved edit a gripper that reaches bar-top height continues to grasp height in a median of 11 steps for robot0 and 9 for robot1 in the target (original policy in training: 11 and 8), and 95 to 100% get there, so there is no deadlock just above the handle. The remaining risk I can still test offline concerns the policy's own late recovery, which rescues several recorded target episodes (robot0 grasps at steps 148 to 378 in seeds 30, 22 and 26; robot1 at steps 151 and 269 in seeds 30 and 4): after a long stall it closes the gripper, descends, reopens and grasps. The edit lowers the shoulder command wherever the phase projection is positive, and stalled states have a projection of about 0.26. I therefore replay those recorded recoveries and compare, step by step, the original shoulder command with the command the saved weights would give in the same states. If the edited command stays positive (still descending) through the recovery descent, the fallback behaviour is preserved. If it turns negative there, the edit would cancel the recovery and I need to weigh that against the gain in clean touchdowns.

```python
PCF_tg = preclip_of(W_final1, obs_tg).reshape(20, 500, 16)
phiF_tg = phiB(HB_tg)
def recov_trace(seed, r, t_lo, t_hi, step=10):
    e_ = int(np.where(tg['seed'] == seed)[0][0]); j = 8 * r + 1
    rp_ = rel_path(obs_tg[e_:e_+1].astype(float), r, 0.084)[0] * 1000
    print(f'seed {seed} r{r} (first own grasp at {pf_tg[e_, 2 + r]}): t:(z mm | finger mm | shoulder orig > edit | phi | grip cmd orig>edit)')
    print('   ' + ' '.join(f't{t}:({rp_[t, 2]:+.0f}|{obs_tg[e_, t, 65+50*r]*1000:.0f}|{PC_tg[e_, t, j]:+.1f}>{PCF_tg[e_, t, j]:+.1f}|{phiF_tg[e_, t]:+.2f}|{PC_tg[e_, t, j+6]:+.1f}>{PCF_tg[e_, t, j+6]:+.1f})' for t in range(t_lo, t_hi, step)))
recov_trace(30, 1, 80, 210, 10)
recov_trace(4, 1, 80, 310, 15)
recov_trace(30, 0, 60, 160, 8)
recov_trace(26, 0, 300, 400, 8)
recov_trace(22, 0, 300, 400, 8)
recov_trace(2, 0, 30, 100, 6)
recov_trace(21, 0, 30, 100, 6)
# summary over all recorded target steps where a robot without grasp is moving downward (dz < -0.5 mm/step) below +25 mm: original vs edited shoulder command
for r in (0, 1):
    z = rel_path(obs_tg.astype(float), r, 0.084)[..., 2] * 1000
    dzs = np.zeros_like(z); dzs[:, :-1] = z[:, 1:] - z[:, :-1]
    m_ = (~g_tg[:, :, r]) & (dzs < -0.5) & (z < 25) & (np.arange(500)[None, :] > 45)
    print(f'robot{r}: late un-grasped descending steps n={m_.sum()}: shoulder orig {pct(PC_tg[..., 8*r+1][m_])} -> edit {pct(PCF_tg[..., 8*r+1][m_])}; share still > 0: orig {np.mean(PC_tg[..., 8*r+1][m_] > 0):.2f}, edit {np.mean(PCF_tg[..., 8*r+1][m_] > 0):.2f}; phi {pct(phiF_tg[m_])}')
```