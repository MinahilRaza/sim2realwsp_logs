HYPOTHESIS: The policy reads the gripper's state almost entirely from finger 1; with the target's weak fingers, finger 0 (the one that meets and carries the handle) behaves differently from finger 1: on entry it stalls or is pinned against the handle face while finger 1 opens, so the policy thinks the gripper is open and keeps pushing forward, which holds the weak finger by friction; in the pull it is forced fully open while finger 1 closes on nothing, so the policy thinks the grasp is empty and pulls 20-30% less.

The full candidate restores the pull where it was weak. In target episode 1 the commanded pull during the hold rises from 47-70 to 86-105 mrad/step, above the 71-93 of its training twin, whose door kept creeping open; episodes 10, 16 and 18 move from about 58 to about 88, and the averages over all holds become 111 in the target against 108 in training under the same weights. A share of 0.5 would push the target to 123, more than needed, so I keep the invariance-derived share (0.29 from the measured hold configurations). For the comparison of fundamentally different fixes I will now build the alternative that changes only the gripper output: strengthen the reading of the "near the handle" unit 29 by a[7] so that the gripper opens earlier and without hesitation. I will quantify what it achieves on the recorded rollouts in both environments: the shift in opening start, the finger 0 opening that the capped finger speed would allow at first contact, how many contacts happen before opening has even started, and its effect on the stuck-state push and on the hold-phase pull.

```python
def build_A(Wd, alpha=0.2, unit=29):
    Wn = {k:v.copy() for k,v in Wd.items()}
    Wn['W2'][7,unit] += alpha; Wn['b2'][7] -= alpha          # delta a7 = alpha*(h1_29 - 1): -2*alpha near the handle, 0 far away and in pull/hold
    return Wn
WA = build_A(W, 0.2)
def open_start(a7):
    for t in range(15, 120):
        if a7[t]<0 and a7[t+1]<0: return t
    return -1
rows=[]
for name,O in [('train',To),('target',Go)]:
    E = O.shape[0]
    for e in range(E):
        b = a_out(W,O[e])[:,7]; a = a_out(WA,O[e])[:,7]
        lag = -(O[e,:,60]+O[e,:,61])
        tc = np.where((lag>0.002)&(np.arange(500)>20))[0]; tc = int(tc[0]) if len(tc) else -1          # first finger-0 contact (lag > 2 mm)
        ts0, ts1 = open_start(b), open_start(a)
        rate = 0.0025 if name=='target' else 0.004
        f_base = O[e,tc,60] if tc>=0 else np.nan
        f_A = min(0.04, O[e,ts1,60] + rate*max(0, tc-ts1-1.5)) if tc>=0 else np.nan
        rows.append(dict(env=name, ep=e, t_open_base=ts0, t_open_A=ts1, t_contact=tc, f0_contact_base=f_base, f0_contact_A=f_A))
dA = pd.DataFrame(rows)
for name in ['train','target']:
    q = dA[dA.env==name]; c = q[q.t_contact>=0]
    print(f'{name}: opening start shifts by {np.mean(q.t_open_base-q.t_open_A):.1f} steps (median {np.median(q.t_open_base-q.t_open_A):.0f}, max {np.max(q.t_open_base-q.t_open_A):.0f}); episodes with finger-0 contact {len(c)}/{len(q)};'
          f' contact before/at opening start+2 (base) {int((c.t_contact<=c.t_open_base+2).sum())}; finger0 at contact: base mean {1000*c.f0_contact_base.mean():.1f} mm, A (kinematic bound) {1000*c.f0_contact_A.mean():.1f} mm; contacts with f0>=35mm: base {int((c.f0_contact_base>=0.035).sum())}, A {int((c.f0_contact_A>=0.035).sum())}')
print(dA[dA.env=='target'].round(4).to_string(index=False))
# effect on a7 by phase and on stuck push / hold pull
for name,O in [('train',To),('target',Go)]:
    line = name+': mean a7 base->A by phase: '
    for k,m in phases(O).items():
        S = O[m][::3]; line += f'{k.split()[0]} {a_out(W,S)[:,7].mean():+.2f}->{a_out(WA,S)[:,7].mean():+.2f}; '
    print(line)
S = np.concatenate([Go[5,44:150],Go[14,48:112],Go[7,34:100]]); Sh = Go[phases(Go)['hold hinge>.3']][::5]
for nm,w in [('base',W),('A: earlier opening',WA),('B: re-read 0.29',reread_weights(W,0.29)),('B+C: re-read + lag detector',build_gate2(reread_weights(W,0.29),0.025,0.0035,0.00125,5.0,30.0,REF)[0])]:
    St_ = To.reshape(-1,64)[::9]
    print(f'{nm:30s} stuck-entry push (target) {1000*adv_rate(a_out(w,S)).mean():+6.1f} mm/step | hold pull target {1000*pull_rate(a_out(w,Sh)).mean():6.1f} | mean|d action| on training rollouts {np.abs(np.clip(a_out(w,St_),-1,1)-np.clip(a_out(W,St_),-1,1)).mean():.4f}')
```