HYPOTHESIS: The target gripper is weak (finger speed capped near 0.05 m/s versus 0.157 in training), so finger 0 cannot open while its tip overlaps the handle in depth; the policy reads opening almost only from finger 1, believes the gripper is open and keeps pushing, and later under-commands the pull.

The tracking fit shows the arm realises only about 15% of a commanded step at steady state (time constant about 3 steps), identically in both environments, so a commanded 27 mm/step retreat is about 4 mm/step in reality and the excursion while the finger opens is a few centimetres at most. The per-episode check exposes a weakness, however: in the actual stuck states the edit reverses the push in episodes 5, 6, 7, 9, 16 and 18, but in failure episode 14 it only weakens it (-33.5 to -9.7 mm/step, still advancing in 69% of stuck states), and in training episode 11 likewise (-33.9 to -21.2). So the fixed injected shift is not strong enough in the states where finger 0 is stuck part-way open with the handle slightly turned. I will now look at what distinguishes those states (finger values, handle angle, detector value) and measure the response against injection strength (0.5x to 2x). I will also compare with the "ideal" counterfactual of actually feeding the policy less-open finger readings (2.5 cm and 4 cm). If ep14 and train ep11 flip to retreat at a moderately higher strength without saturating the others, a stronger, still principled setting (reading the gripper as closed during a lag) is justified.

```python
def scaled(Wd, k):
    Wn = {kk: vv.copy() for kk, vv in Wd.items()}
    v_half = Wd['W1'][:, 61].copy()          # = v/2
    Wn['W1'][:, 61] = k * v_half
    Wn['b1'] = Wd['b1'] + (k - 1) * v_half   # keep zero contribution when detector off (h=-1)
    return Wn
def stuck_sets():
    sets = {}
    for e in [5, 6, 7, 9, 14, 16]:
        sets['tg%d' % e] = Otg[e][det_tg[e] > 0.5]
    for e in [9, 11, 53, 56]:
        sets['tr%d' % e] = Otr[e][det_tr[e] > 0.5]
    return sets
SS = stuck_sets()
print('state summary of stuck sets: f0 mean, f1 mean, lag mean(mm), hq mean, hl_x mean, det mean')
for k_, S in SS.items():
    hl = h_local(S)
    print('  %-5s n=%3d f0 %.4f f1 %.4f lag %5.1f hq %+.3f hl %s det %.2f' % (k_, len(S), S[:, 60].mean(), S[:, 61].mean(), -1000 * (S[:, 60] + S[:, 61]).mean(), S[:, 13].mean(), np.round(hl.mean(0), 4), gate_val(WFULL_, S).mean()))
print('\ncommanded depth motion x (mm/step, + = retreat) [frac of states retreating] and a7, vs injection strength k')
hdr = '  set   | orig        | k=0.5       | k=1 (saved) | k=1.5       | k=2         | reread-only + obs less open 2.5cm | 4cm'
print(hdr)
WRE = reread_weights(WORIG_, 0.29)
for k_, S in SS.items():
    row = '  %-5s |' % k_
    for Wd in [WORIG_, scaled(WFULL_, 0.5), WFULL_, scaled(WFULL_, 1.5), scaled(WFULL_, 2.0)]:
        a = a_out(Wd, S); x_ = local_disp(a)[:, 0]
        row += ' %+5.1f[%.2f]%+.1f |' % (x_.mean(), (x_ > 0).mean(), np.clip(a[:, 7], -1, 1).mean())
    for c_ in [0.025, 0.04]:
        S2 = S.copy(); S2[:, 60] = np.maximum(S[:, 60] - c_, 0.0); S2[:, 61] = np.minimum(S[:, 61] + c_, 0.0)
        a = a_out(WRE, S2); x_ = local_disp(a)[:, 0]
        row += ' %+5.1f[%.2f]%+.1f |' % (x_.mean(), (x_ > 0).mean(), np.clip(a[:, 7], -1, 1).mean())
    print(row)
```