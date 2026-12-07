HYPOTHESIS: The policy reads the gripper's state almost entirely from finger 1; with the target's weak fingers, finger 0 (the one that meets and carries the handle) behaves differently from finger 1: on entry it stalls against the handle while finger 1 opens, so the policy thinks the gripper is open and jams the arm forward; in the pull it is forced fully open while finger 1 closes on nothing, so the policy thinks the grasp is empty and pulls 20-30% less.

The edited weights reproduce the idealised correction. In the stuck states the commanded advance turns from a hard push into a hold-back or retreat (target episode 5: +33 to -12; episode 14: +32 to about 0 to +8; episodes 7 and 9, where finger 0 is pinned fully closed: to about -36 and -39), a[7] goes firmly to open, and the ordinary training entries are unchanged (+27.1 to +25.9, +25.7 to +25.8). Away from lag events the actions differ from the re-read-only weights by 0.003 on average. Two things worry me: the response in the pinned cases is a saturated retreat, which may carry the arm far enough away to restart the approach, and the detector fires in 8 of 20 target episodes, four of which succeed today, so a too-violent response could cost episodes. A gentler setting that removes the push without commanding a strong retreat seems safer, since the stalled finger was only just held by friction (it creeps in episode 14). I will tabulate the commanded advance in each group of stuck states for several response sizes and switch-on lags, and add the hinge angle to the detector so it cannot fire during the pull.

```python
def build_gate2(Wd, c, centre, width, beta, gamma, ref_states, unit=U):
    Wn, v, mact = build_gate(Wd, c=c, centre=centre, width=width, beta=beta, ref_states=ref_states, unit=unit)
    m6, s6 = NORM['obs_mean'][6], sd[6]
    Wn['W0'][unit,6] = -gamma*s6
    Wn['b0'][unit] = Wn['b0'][unit] - gamma*m6
    return Wn, v
sets = {'tg5 44-60':Go[5,44:61], 'tg5 60-150':Go[5,60:150], 'tg14 48-60':Go[14,48:61], 'tg14 60-112':Go[14,60:112], 'tg7 34-100':Go[7,34:100], 'tg9 31-350':Go[9,31:350],
        'tg16 38-60':Go[16,38:61], 'tg6 41-59':Go[6,41:60], 'tr9 31-115':To[9,31:116], 'tr11 53-128':To[11,53:129], 'tr56 36-62':To[56,36:63], 'tr53 34-66':To[53,34:67], 'tr5 44-58 ok':To[5,44:59]}
print('commanded advance (mm/step); base: ' + ' | '.join(f'{k} {1000*adv_rate(a_out(W,S)).mean():+.0f}' for k,S in sets.items()))
cfgs = [(0.02,0.0035),(0.02,0.003),(0.025,0.0035),(0.025,0.003),(0.03,0.0035),(0.03,0.003)]
store = {}
for c,centre in cfgs:
    Wg,_ = build_gate2(WB, c, centre, 0.00125, 5.0, 30.0, REF); store[(c,centre)] = Wg
    line = f'c={c} centre={1000*centre:.1f}mm: '
    for k,S in sets.items():
        o = a_out(Wg,S); line += f'{1000*adv_rate(o).mean():+4.0f}(g{gate_val(Wg,S).mean():.2f},a7 {o[:,7].mean():+.1f}) | '
    print(line)
# pull-phase lag events in training must not trigger: gate statistics by phase for one config
Wg = store[(0.025,0.003)]
for name,O in [('train',To),('target',Go)]:
    g = gate_val(Wg, O.reshape(-1,64)).reshape(O.shape[0],500)
    print(name, {k: (round(float(g[m].mean()),4), round(float(g[m].max()),2)) for k,m in phases(O).items()}, ' episodes with gate>0.5:', np.where((g>0.5).any(1))[0].tolist())
```