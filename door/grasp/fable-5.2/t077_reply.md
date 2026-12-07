HYPOTHESIS: The policy relies on finger force to finish opening while its fingertip is already touching the handle; the target gripper is too weak for that, so finger 0 stalls under the arm's forward push while the policy, reading finger 1 as open, keeps pushing, and later it under-commands the pull because the hold reading looks like an empty gripper.

The recordings support the assumption behind the relief with a clear dose-response. Across 567 target states where finger 0 is part open and behind, it essentially never moves while the commanded forward push is stronger than -30 mm/step (2% moving, 0.04 mm per step, n=511). It moves in 54% of states at -30 to -20, 88% at -20 to -10, and in every state at -10 or weaker, at the full 2.5 mm/step once the push is non-negative. Episodes 6 and 16 show the same thing in sequence: the finger creeps under full push and runs free the moment the push eases. Causality could partly run the other way, since a moving finger changes the reading, but the pattern is what friction under the arm's push predicts, and the relief sets the push to zero or below in 98.6% of such states. Next I check the finger re-read's effect outside the jam phases, since it changes the reading whenever the fingers are asymmetric. I will compare turn and pull commands in episodes without any lag event, for both environments, and tabulate how the hold pull depends on the re-read share, to confirm that 0.29 (the value that makes the two environments' hold readings equal) is not a knife-edge.

```python
no_lag_tg = [e for e in range(20) if not (det_tg[e] > 0.5).any()]
no_lag_tr = [e for e in range(100) if not (det_tr[e] > 0.5).any()]
print('episodes without lag events: target %d, train %d' % (len(no_lag_tg), len(no_lag_tr)))
for nm, O, eps_ in [('TRAIN', Otr, no_lag_tr), ('TARGET', Otg, no_lag_tg)]:
    Osub = O[eps_]
    S = Osub.reshape(-1, 64)
    Ao = a_out(WORIG_, S).reshape(len(eps_), 500, 8); Aq = a_out(Wsaved, S).reshape(len(eps_), 500, 8)
    pm = phase_masks(Osub)
    print(nm, '(no-lag episodes)')
    for pn, m in pm.items():
        if m.sum() == 0: continue
        to = 1000 * (0.05 * np.clip(Ao[m][:, :7], -1, 1) @ g_turn); tq = 1000 * (0.05 * np.clip(Aq[m][:, :7], -1, 1) @ g_turn)
        po = 1000 * pull_rate(Ao[m]); pq = 1000 * pull_rate(Aq[m])
        do = local_disp(Ao[m]); dq_ = local_disp(Aq[m])
        print('   %-15s n=%5d | turn rate %6.1f -> %6.1f | pull rate %6.1f -> %6.1f | cmd [x y z] %s -> %s | a7 %+.2f -> %+.2f ; a7 sign flips %.3f' % (pn, m.sum(), to.mean(), tq.mean(), po.mean(), pq.mean(), do.mean(0).round(1), dq_.mean(0).round(1), Ao[m][:, 7].mean(), Aq[m][:, 7].mean(), (np.sign(Ao[m][:, 7]) != np.sign(Aq[m][:, 7])).mean()))
# sensitivity of the hold pull to the re-read share (re-read only; no other parts)
mh_tg = Otg[:, :, 6] > 0.3; mh_tr = Otr[:, :, 6] > 0.3
late1 = Otg[1, 300:500]
print('\nre-read share sensitivity (re-read only): hold reading (mm) target / train | hold pull x1e3 target / train | ep1 late pull | gripper cmd in hold target / train')
for s_ in [0.0, 0.1, 0.2, 0.29, 0.4, 0.5]:
    Ws = reread_weights(WORIG_, s_)
    rt = 1000 * ((1 - s_) * 0.0004 + s_ * 0.0401); rr = 1000 * ((1 - s_) * 0.0069 + s_ * 0.0245)
    at = a_out(Ws, Otg[mh_tg]); atr = a_out(Ws, Otr[mh_tr])
    print('   s=%.2f | %5.1f / %5.1f | %6.1f / %6.1f | %6.1f | %+.2f / %+.2f' % (s_, rt, rr, 1000 * pull_rate(at).mean(), 1000 * pull_rate(atr).mean(), 1000 * pull_rate(a_out(Ws, late1)).mean(), at[:, 7].mean(), atr[:, 7].mean()))
```