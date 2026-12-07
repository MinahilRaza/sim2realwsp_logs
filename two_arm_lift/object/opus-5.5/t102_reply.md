HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar and presses down; the heavy pot does not slide, so the gripper parks. The hold set point, tuned to the smaller pot, also leaves the pot only marginally above 10 cm.

The gate rarely fires in the last 15 steps before a successful first grasp: 4-6% in training, 4%/12% in the target. It fired earlier in several target successes that only grasped after long stalls (seed 2 r0: 43 steps, seed 30 r1: 132 steps, seed 21 r0: 51 steps), which is exactly the behaviour it is meant to shorten. However, the commanded motion changes by more than 1 cm in 50-74% of pre-grasp states. That comes mostly from E1 and from the mean-ablation of the 12+2 repurposed units, whose side effect on approach-phase actions is 0.084 rms. The units were picked by their overall effect, which is dominated by hold-phase data. I'll re-select them by their worst-case effect across approach (t<80) and hold (t≥100) states separately. Then I'll rebuild and compare the side effects and the surrogate result with WG2. If the approach-phase side effect drops noticeably with no loss in gate fidelity, the new build replaces WG2.

```python
tix_sub = np.tile(np.arange(500), len(Otr)+len(Otg))
rng_ = np.random.default_rng(1)
idx_a = rng_.choice(np.where(tix_sub < 80)[0], 4000, replace=False); idx_h = rng_.choice(np.where(tix_sub >= 100)[0], 4000, replace=False)
def unit_effects(W_, Os_):
    _, _, h0s, _, h1s, outs = policy_forward(W_, Os_); h0s = np.asarray(h0s); h1s = np.asarray(h1s); outs = np.asarray(outs)
    D_ = 1 - h1s**2; am_ = (np.abs(outs) < 1).astype(float)
    e0 = np.array([np.sqrt(np.mean(((((mu0[u] - h0s[:, u])[:, None]*W_['W1'][:, u][None, :])*D_) @ W_['W2'].T * am_)**2)) for u in range(256)])
    e1 = np.array([np.sqrt(np.mean((((mu1[v] - h1s[:, v])[:, None]*W_['W2'][:, v][None, :])*am_)**2)) for v in range(256)])
    return e0, e1
e0a, e1a = unit_effects(WV, Ocat[idx_a]); e0h, e1h = unit_effects(WV, Ocat[idx_h])
score0 = np.maximum(e0a/np.median(e0a), e0h/np.median(e0h)); score1 = np.maximum(e1a/np.median(e1a), e1h/np.median(e1h))
L0U2 = [int(u) for u in np.argsort(score0)[:12]]; L1U2 = [int(v) for v in np.argsort(score1)[:2]]
print('new L0U', L0U2, 'appr eff', np.round(e0a[L0U2],4), 'hold eff', np.round(e0h[L0U2],4))
print('old L0U', L0U, 'appr eff', np.round(e0a[L0U],4), 'hold eff', np.round(e0h[L0U],4))
print('new L1U', L1U2, np.round(e1a[L1U2],4), np.round(e1h[L1U2],4), '| old', L1U, np.round(e1a[L1U],4), np.round(e1h[L1U],4))
WG3 = build_gate_band(WV, L0U2, L1U2, mu0, mu1)
_, _, _, _, h1g3, outg3 = policy_forward(WG3, Ocat); h1g3 = np.asarray(h1g3); outg3 = np.clip(np.asarray(outg3), -1, 1)
for r in (0,1):
    Gb = (h1g3[:, L1U2[r]] + 1)/2; Gi = gate_band_spec[0](Ocat, r)
    print(f"WG3 r{r}: built vs ideal corr {np.corrcoef(Gb, Gi)[0,1]:.3f} mean|diff| {np.mean(np.abs(Gb-Gi)):.4f}")
for nm_, m__ in [('t<80', tix < 80), ('t>=100', tix >= 100)]:
    for wn_, og_ in [('WG2', outg), ('WG3', outg3)]:
        d_ = og_[m__] - ref_[m__]
        print(f"  {nm_} {wn_} vs WV+ideal: rms {np.sqrt(np.mean(d_**2)):.4f} p99 {np.percentile(np.abs(d_),99):.3f} j2 bias {d_[:,1].mean():.3f}/{d_[:,9].mean():.3f}")
for env_, O_ in [('TG', O0_tg), ('TR', O0_tr)]:
    TR_, AC_ = surrogate_pre(WG3, O_, T=61); summarize4(env_+' WG3', TR_); summarize2(env_+' WG3', TR_, AC_)
```