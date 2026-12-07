HYPOTHESIS: The 2-step action delay destabilises the arm's lateral and yaw control, carried by the roll and yaw joints 0, 2, 4 and 6 whose position gains (48 to 111 per radian) were tuned for an undelayed arm; their slow limit cycle (8 to 15 steps) feeds through the joint-velocity inputs into the gripper output, which closes too early during descent and, because the fingers respond only to the sign of the command, opens the hand after 5 to 8 consecutive slightly negative commands during the hold.

The candidate now passes in every phase. Under the target response the original policy has a growing oscillatory mode in 41 to 91 percent of states across reach, descent, lift and hold; with joints 0, 2, 4, 6 at 0.5 that falls to 0 percent in seven of the eight state sets and 1 percent in the last, with the 90th percentile radius at 0.91 to 0.97. It is robust to the delay: 0 percent at 1 step and 0 to 13 percent at 3 steps, better than 0.55 (up to 24 percent) and similar to scaling all seven joints. Under the training response it also calms the step-to-step chatter (0 to 42 percent of states against 30 to 90), so I expect no harm there. The offline check I am committing to before saving is this: with the edit, the action on joints 0, 2, 4, 6 must equal the clipped half of the original pre-clip output on every recorded observation, the other four action dimensions must be bit-identical, and the loop-model result above must hold for the saved weights. One practical question remains, whether halving the lateral commands leaves enough time to line up with the cube before the grasp, so I will also measure how early the lateral offset settles in the recordings and how much lateral joint travel the reach needs. I will save the edit, verify it from the saved files, keep a copy, and update the notes.

```python
import numpy as np, shutil, os

# lateral alignment slack: when does |g2c_y| settle below 5 mm, relative to the trigger; lateral joint travel needed
def align_stats(o, a, eps):
    out = []
    for e in eps:
        tt = first_sustained_close(a, e)
        if tt is None or tt < 40: continue
        y = np.abs(o[e, :tt, 8])
        late = np.where(y > 0.005)[0]
        t_set = (late[-1] + 1) if len(late) else 0
        travel = np.abs(o[e, tt, 10:17] - o[e, 0, 10:17])
        out.append(np.r_[t_set, tt, y[tt - 1], travel[[0, 2, 4, 6]]])
    return np.array(out)
for nm, o, a, n in [('train', otr, atr, 100), ('target', otg, atg, 20)]:
    S = align_stats(o, a, range(n))
    print('%s: step at which |g2c_y| last exceeds 5 mm: median %.0f (90th pct %.0f); trigger step median %.0f; |g2c_y| at trigger median %.4f; lateral joint travel to trigger (rad) median %s, max %s' % (
        nm, np.median(S[:, 0]), np.percentile(S[:, 0], 90), np.median(S[:, 1]), np.median(S[:, 2]), np.median(S[:, 3:], 0).round(3), S[:, 3:].max(0).round(3)))
print('speed per unit action in target %.3f rad/s -> at half command 0.5 the travel per step is %.4f rad' % (Gss_tg, 0.5 * Gss_tg * 0.05))

# ---- the edit: rows 0,2,4,6 of W2 and entries 0,2,4,6 of b2 multiplied by 0.5 ----
G_FINAL, J_FINAL = 0.5, [0, 2, 4, 6]
W2o, b2o = load_original('W2'), load_original('b2')
W2n, b2n = W2o.copy(), b2o.copy()
W2n[J_FINAL] = W2o[J_FINAL] * G_FINAL
b2n[J_FINAL] = b2o[J_FINAL] * G_FINAL
save_edit('W2', W2n.astype(W2o.dtype)); save_edit('b2', b2n.astype(b2o.dtype))
print('\nedited tensors:', edited())

# ---- verification from the saved weights ----
Wc = current_weights()
for n in NAMES:
    print('  %-3s changed: %s  max abs change %.4f' % (n, not np.array_equal(Wc[n], load_original(n)), np.abs(Wc[n] - load_original(n)).max()))
obs_all = np.concatenate([otr.reshape(-1, 60), otg.reshape(-1, 60)])
pre0 = policy_forward(W, obs_all)[5]; A0 = policy_act(W, obs_all); A1 = policy_act(Wc, obs_all)
other = [1, 3, 5, 7]
print('unchanged action dims (1,3,5,gripper): max abs diff %.2e' % np.abs(A1[:, other] - A0[:, other]).max())
print('edited dims equal clip(0.5 * original pre-clip output): max abs diff %.2e' % np.abs(A1[:, J_FINAL] - np.clip(G_FINAL * pre0[:, J_FINAL], -1, 1)).max())

# loop model with the SAVED weights (gains recomputed from the saved policy, not from the cached original)
def frac_osc_saved(nm_states, Gfn, P, E, d):
    rs = []
    for ob in nm_states:
        K = policy_gain(Wc, ob); G = Gfn(ob)
        n = 7 * (4 + d); A = np.zeros((n, n)); s = lambda i: slice(7 * i, 7 * i + 7); I = np.eye(7)
        ca, cv, da, dv = [np.diag(P[:, i]) for i in range(4)]; eu, e1, e2 = [np.diag(E[:, i]) for i in range(3)]
        Kq = K[:7] @ G; Kv = K[:7, 31:38]; Kacc = K[:7, 38:45]
        Arow = np.zeros((7, n)); Arow[:, s(0)] = Kq; Arow[:, s(1)] = Kv + Kacc @ e1; Arow[:, s(2)] = Kacc @ e2; Arow[:, s(3)] = Kacc @ eu
        if d == 0: Urow = Arow
        else: Urow = np.zeros((7, n)); Urow[:, s(3 + d)] = I
        A[s(0), s(0)] = I; A[s(0), s(1)] = cv; A[s(0)] += ca @ Urow
        A[s(1), s(1)] = dv; A[s(1)] += da @ Urow
        A[s(2), s(1)] = I; A[s(3)] = Urow
        if d >= 1:
            A[s(4)] = Arow
            for i in range(1, d): A[s(4 + i), s(3 + i)] = I
        ev = np.linalg.eigvals(A); ang = np.abs(np.angle(ev)); fast = ang > 2 * np.pi / 40
        rs.append(np.abs(ev[fast]).max() if fast.any() else 0.0)
    rs = np.array(rs); return (rs > 1.001).mean(), np.percentile(rs, 90)
print('\nSaved policy, target response (delay 2): fraction of states with a growing oscillatory mode / 90th pct radius')
for nm, states, Gfn in [('descent/train', D_tr, obs_jac_q), ('descent/target', D_tg, obs_jac_q), ('hold/train', H_tr, obs_jac_hold), ('hold/target', H_tg, obs_jac_hold),
                        ('reach/target', extra['reach/target'][0], obs_jac_q), ('lift/target', extra['lift/target'][0], obs_jac_hold)]:
    print('  %-15s %.2f / %.3f' % ((nm,) + frac_osc_saved(states, Gfn, P_tg, E_tg, 2)))

os.makedirs('/work/best_1', exist_ok=True)
for f in os.listdir('/work/edited'):
    shutil.copy(os.path.join('/work/edited', f), os.path.join('/work/best_1', f))
print('\ncopied to /work/best_1:', os.listdir('/work/best_1'))
open('/work/notes.md', 'a').write("""
## Saved edit (run 20) = best_1
- W2 rows 0,2,4,6 and b2 entries 0,2,4,6 multiplied by 0.5 (action gain of the roll/yaw joints halved). Nothing else changed.
- Loop model, target response delay 2: growing oscillatory mode in 0-1% of states in reach/descent/lift/hold (original 41-91%). Delay 3: 0-13%. Delay 1: 0%. Training response: chatter 0-42% of states (original 30-90%).
- On recorded target limit cycles the slow component of the edited command is 0.5-0.63 of the original (max 0.8).
- Drops in target ep 1 and 13 follow 6-8 consecutive negative gripper commands (fingers respond to the sign only); ep 15 is a bad initial grasp.
- Slower descent alone shifts trigger 3 mm higher (about cancelled by the gripper's own 2-step delay).
""")
print('notes updated')
```