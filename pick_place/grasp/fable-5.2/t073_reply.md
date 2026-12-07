HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper, so at the arm reversal the fingers are still well above carton width and the lifting hand tips the carton, and the release takes about 20 steps instead of 7, so the hand carries the carton 3-7 cm further toward the far edge of the compartment before it drops.

Both release variants advance the open command by the needed amount with the same spread: the constant reduction of 2.5 through hold and carry (phase units) gives a median advance of 12.5 steps with 86% of training carries in the 8-18 step window, and the progress-unit version at 3.0 gives 13 steps and 82%; the progress units do not tighten the timing. In the 8 recorded target carries the constant version gives 7-14 steps for the six normal ones and 24-25 for the two late-command failures (seeds 4, 17), which is the direction those need, and a7 stays negative through the 20-step release window (0.12 close commands on average). So the simpler option wins: one set of phase units carries both parts, +delta before the reversal and -kappa after it. I now assemble that combined edit and check it across gripper speeds from 0.045 to 0.183 for delta 0.6, 0.7 and 0.8 with kappa 2.5, to see how sensitive the grasp coordination is to the strength and to a gripper that is somewhat slower or faster than estimated.

```python
def edit_combined(Wd, delta, kappa, units=A_units, signs=sA):
    """gripper output += delta while the phase units are in their approach state, -= kappa once they have switched (hold/carry/after)."""
    Wn = {k: np.array(v, copy=True) for k, v in Wd.items()}
    X = (delta + kappa)/2.0
    for u, s in zip(units, signs): Wn['W2'][7, u] += s*X/len(units)
    Wn['b2'][7] += (delta - kappa)/2.0
    return Wn
def quick(Wd, s, beta, gamma):
    Ws, A7s, ARMs = replay(Wd, D['tr'], eps_v, TMAX, s=s, beta=beta, gamma=gamma, w_floor=None)
    for i in range(len(eps_v)):
        seg = slice(trev_v[i]-18, TMAX+1); Ws[i, seg] = np.maximum(Ws[i, seg], gw_v[i])
    gap0 = Ws[idx, trev_v] - gw_v
    kc = np.full(len(idx), -5.0)
    for i in idx:
        hit = np.where(Ws[i, trev_v[i]-40:trev_v[i]+6] < 60)[0]
        if len(hit): kc[i] = 40 - hit[0]
    # arrival at grasp opening (within 2 mm), steps before reversal
    ka = np.full(len(idx), -6.0)
    for i in idx:
        hit = np.where(Ws[i, trev_v[i]-18:trev_v[i]+6] <= gw_v[i] + 2)[0]
        if len(hit): ka[i] = 18 - hit[0]
    return dict(w15=np.median(Ws[idx, trev_v-15]), w10=np.median(Ws[idx, trev_v-10]), w5=np.median(Ws[idx, trev_v-5]), gap0=np.median(gap0), ok5=(gap0 <= 5).mean(), ok10=(gap0 <= 10).mean(),
                k60=np.median(kc), early12=(kc > 12).mean(), arr_med=np.median(ka), arr_gt6=(ka > 6).mean(), arr_in=((ka >= -3) & (ka <= 6)).mean())
rows = []
for s_, (b_, g_) in [(0.045, (B_TG, G_TG)), (0.059, (B_TG, G_TG)), (0.075, (B_TG, G_TG)), (0.10, (B_TG, G_TG)), (0.183, (B_TR, G_TR))]:
    for nm, Wd in [('original', W), ('d0.6', edit_combined(W, 0.6, 2.5)), ('d0.7', edit_combined(W, 0.7, 2.5)), ('d0.8', edit_combined(W, 0.8, 2.5))]:
        rows.append(dict(speed=s_, edit=nm, **quick(Wd, s_, b_, g_)))
Q = pd.DataFrame(rows)
print('grasp coordination in the replay vs gripper speed (arr = finger arrival at grasp opening, steps before reversal; arr_in = share arriving between -3 and +6 as in training)')
print(Q.round(2).to_string(index=False))
```