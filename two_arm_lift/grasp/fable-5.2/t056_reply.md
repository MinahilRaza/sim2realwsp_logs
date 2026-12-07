HYPOTHESIS: In the target environment robot0's gripper closes at half speed, so the finger-velocity signal that holds robot0's arm at the handle while its fingers travel is half as strong; robot0's hand rises before its fingers have clamped handle0, giving high, missed or slipping grasps.

Run 55 puts all candidates on the same real-state test. Scale 2 has the smallest deviation from the training reference command, (2.8, 0.6, 1.1) mm/step against (8.6, 4.2, 9.9) for the original, with premature lift commands in 5% of states against 22% (reference 2%). Scale 1.5 leaves 12% early lift, scales 2.5 and 3 overshoot the horizontal command, the top-20-units version leaves a 5.9 mm/step horizontal error, and the gripper-bias edit does not touch the gate and flips 13% of gripper decisions. One consequence of the fix still needs evidence: with the gate restored, robot0 holds its approach command for about 21 steps instead of 9. That command is not zero (about -27 mm/step sideways and -16 down), so I need to know how far the hand really travels relative to handle0 during that extra time. I will measure the actual hand motion per step during finger travel in both environments, and the grip-to-handle offset at first contact in the target episodes where robot0 did wait, compared with their training twins. If the offsets at contact stay inside the range that training grasps tolerated, the longer wait is safe; if the hand drifts well outside that range, I would need to temper the edit.

```python
def drift(O_, base_m):
    e_, t_ = np.where(base_m); ok = t_ < 498
    e_, t_ = e_[ok], t_[ok]
    dv = 1000 * (O_[e_, t_ + 1, 54:57] - O_[e_, t_, 54:57])            # actual hand motion mm/step
    drel = 1000 * (O_[e_, t_ + 1, 13:16] - O_[e_, t_, 13:16])          # change of handle - grip offset
    dh = 1000 * (O_[e_, t_ + 1, 7:10] - O_[e_, t_, 7:10])              # handle0 motion
    return dv, drel, dh
for nm, O_, bm in [('train', obs_tr, base_trm), ('target', obs_tg, base_tg)]:
    dv, drel, dh = drift(O_, bm)
    print(f"{nm}: actual hand0 motion mm/step mean {np.round(dv.mean(0), 2).tolist()} (|.| mean {np.round(np.abs(dv).mean(0), 2).tolist()}) | offset change mean {np.round(drel.mean(0), 2).tolist()} | handle0 motion mean {np.round(dh.mean(0), 2).tolist()} abs {np.round(np.abs(dh).mean(0), 2).tolist()}")
# offsets (handle0 - grip site, mm) at first grasp0 contact, and hand travel between close-start and first contact
def contact_table(O_, c0_, pfs, eps):
    rows = []
    for e in eps:
        g0f = int(pfs[e, 2])
        dc = np.diff(c0_[e], prepend=c0_[e, 0]); st = np.where(dc > 1e-6)[0]
        if g0f < 0 or len(st) == 0: rows.append(None); continue
        cs = st[st <= g0f][-1] if np.any(st <= g0f) else st[0]
        # start of the closing run that led to this contact: go back while c0 increasing
        k = g0f
        while k > 0 and c0_[e, k] > -0.99 and c0_[e, k - 1] <= c0_[e, k]: k -= 1
        rows.append(dict(e=e, g0f=g0f, cs=k, dur=g0f - k, off=1000 * O_[e, g0f, 13:16], travel=1000 * (O_[e, g0f, 54:57] - O_[e, k, 54:57]), offs=1000 * O_[e, k, 13:16], potmove=1000 * (O_[e, g0f, 0:3] - O_[e, k, 0:3])))
    return rows
ct_tr = contact_table(obs_tr, c0_tr, tr['phase_first_step'], range(100)); ct_tg = contact_table(obs_tg, c0_tg, tg['phase_first_step'], range(20))
offs_tr = np.array([r_['off'] for r_ in ct_tr if r_ and r_['g0f'] < 150]); succ_c = np.array([tr['success'][r_['e']] for r_ in ct_tr if r_ and r_['g0f'] < 150]).astype(bool)
print('train offsets at first grasp0 contact (handle - grip, mm): pct 5/50/95 x %s y %s z %s' % tuple(np.round(np.percentile(offs_tr[:, i], [5, 50, 95]), 1).tolist() for i in range(3)))
trv = np.array([r_['travel'] for r_ in ct_tr if r_ and r_['g0f'] < 150]); durs = np.array([r_['dur'] for r_ in ct_tr if r_ and r_['g0f'] < 150])
print('train: closing-run duration to contact median %.0f ; hand travel during it mm median %s, pct5 %s pct95 %s' % (np.median(durs), np.round(np.median(trv, 0), 1).tolist(), np.round(np.percentile(trv, 5, 0), 1).tolist(), np.round(np.percentile(trv, 95, 0), 1).tolist()))
print('target episodes: seed succ | g0f dur | offset at contact xyz | hand travel during closing xyz | pot move xyz || train twin: dur | offset | travel')
for j in range(20):
    a = ct_tg[j]; b = ct_tr[seeds_tg[j]]
    fa = 'no grasp0' if a is None else f"{a['g0f']:3d} {a['dur']:3d} | {np.round(a['off'], 0).tolist()} | {np.round(a['travel'], 0).tolist()} | {np.round(a['potmove'], 0).tolist()}"
    fb = 'no grasp0' if b is None else f"{b['dur']:3d} | {np.round(b['off'], 0).tolist()} | {np.round(b['travel'], 0).tolist()}"
    print(f"  {seeds_tg[j]:3d} {int(tg['success'][j])} | {fa} || {fb}")
```