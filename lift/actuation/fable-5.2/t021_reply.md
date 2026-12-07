HYPOTHESIS: The 2-step action delay destabilises the arm's lateral and yaw control, carried by the roll and yaw joints 0, 2, 4 and 6 whose position gains (48 to 111 per radian) were tuned for an undelayed arm; their slow limit cycle (8 to 15 steps) feeds through the joint-velocity inputs into the gripper output, which closes too early during descent and, because the fingers respond only to the sign of the command, opens the hand after 5 to 8 consecutive slightly negative commands during the hold.

The edit is saved and verified from the saved files: only W2 and b2 changed, the four untouched action dimensions are bit-identical on all 60,000 recorded observations, the four edited ones equal the clipped half of the original pre-clip output, and the loop model recomputed from the saved policy shows a growing oscillatory mode in 0 to 1 percent of states under the target response. The lateral travel the reach needs is small (median 0.03 to 0.10 rad, maximum 0.15 rad), which at half command takes at most about 60 of the roughly 120 descent steps, and the residual lateral offset of 6 to 7 mm at the trigger is the same in both environments, so the policy does not rely on fast lateral convergence. What I have not yet pinned down is whether 0.5 is the best trade-off or whether a somewhat lower factor buys meaningful robustness to a longer delay at acceptable cost. I will scan the factor from 0.6 down to 0.3 at delays 2, 3 and 4, and put a number on the cost side with each joint's closed-loop time constant. If a lower factor removes most of the residual instability at delay 3 while the lateral time constants stay well under the 6 to 7 steps the fingers take to close, I will move to it; otherwise 0.5 stays.

```python
import numpy as np

all_sets = ['reach/train', 'reach/target', 'descent/train', 'descent/target', 'lift/train', 'lift/target', 'hold/train', 'hold/target']
print('Gain factor on joints 0,2,4,6: fraction of states with a growing oscillatory mode (period < 40), pooled over the 8 state sets (and worst set), kp25 response')
print('%-6s | %-22s | %-22s | %-22s | %-30s' % ('g', 'delay 2', 'delay 3', 'delay 4', 'training response (delay 0)'))
for g in [1.0, 0.7, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3]:
    cells = []
    for P, E, d in [(P_tg, E_tg, 2), (P_tg, E_tg, 3), (P_tg, E_tg, 4), (P_tr, E_tr, 0)]:
        fr = np.array([frac_osc(s, gv([0, 2, 4, 6], g), P, E, d)[0] for s in all_sets])
        n = np.array([len(cache[s]) for s in all_sets])
        cells.append('%.3f (worst %.2f)' % ((fr * n).sum() / n.sum(), fr.max()))
    print('%-6.2f | %-22s | %-22s | %-22s | %-30s' % (g, cells[0], cells[1], cells[2], cells[3]))

# cost side: single-joint closed-loop time constant 1/(g*Kq*Gss) in control steps, median own-joint position gain over descent+hold states
kq_all = []
for nm in ['descent/train', 'descent/target', 'hold/train', 'hold/target']:
    for K, pre, G in cache[nm]:
        kq_all.append(np.diag(K[:7] @ G))
kq_med = np.median(np.abs(np.array(kq_all)), 0)
print('\nmedian |own-joint position gain| (per rad):', kq_med.round(1))
print('closed-loop time constant in control steps, joints 0,2,4,6:')
print('  training env, original        :', (1 / (kq_med[[0, 2, 4, 6]] * Gss_tr) / 0.05).round(1))
for g in [1.0, 0.6, 0.5, 0.45, 0.4, 0.3]:
    print('  target env, g=%.2f            :' % g, (1 / (g * kq_med[[0, 2, 4, 6]] * Gss_tg) / 0.05).round(1))
print('finger closing time from trigger to contact: train median %.0f steps' % np.nanmedian(Gtr[:, 5] - Gtr[:, 1]))
```