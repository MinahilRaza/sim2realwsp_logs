HYPOTHESIS: The policy times its lateral approach and advance for the fast training gripper; in the target the fingers open three times slower (0.05 m/s cap) and are weak, so finger 0 gets pinned beside the handle or butts on its face while the policy, reading finger 1 as open, keeps pushing, and later under-commands the pull.

The hold analysis supports the re-read part cleanly. In the target hold every episode has finger 0 at its 0.040 limit and finger 1 at about -0.0004 (training: 0.0245 and -0.0069), and the pull command separates outcomes: episodes that reach the 0.40 limit command 100-130, those resting at 0.36-0.39 command 66-80, and failed ep1 commands only 59, decaying to 47 as the door sags from 0.303 to 0.271. With the edit ep1 rises to 97 (87 at the end) and no episode is below 88, which is above the level at which the door currently holds at 0.36-0.39. One design question remains for the injection: in deep jams the base reading is already partly closed, so adding the full 4 cm shift puts the standoff about 7 cm back, further than the network's natural closed-gripper standoff of about 3 cm, whereas the marginal jams need the full strength. I will measure where the standoff (zero crossing of the depth command along the retreat path) lies for each jam type at several injection strengths, using the displaced-state probe. If deep-jam standoffs at 4 cm stay within the range where the open-finger policy was shown to point back at the handle (up to about 10 cm), I keep the single-unit 4 cm design; if they run beyond it, a weaker or two-level response is needed.

```python
def standoff(o, Wd, f=None, smax=0.14):
    ss = np.arange(0, smax + 1e-9, 0.005)
    xs = []
    for s_ in ss:
        o2 = displace(o, s_ * path_dir)
        S = o2[None].copy()
        if f is not None: S = with_fingers(S, f[0], f[1])
        xs.append(local_disp(a_out(Wd, S))[0, 0])
    xs = np.array(xs)
    idx = np.where(xs <= 0)[0]
    return (100 * ss[idx[0]] if len(idx) else np.inf), xs[0]
variants = {'k0.5(1.25cm)': scaled(WFULL_, 0.5), '2.5cm': WFULL_, '3cm': build_gate2(WRE_, c=0.03, centre=0.0035, width=0.00125, beta=5.0, gamma=30.0, ref_states=REF_, unit=61)[0], '4cm': Wnew}
bases2 = {'tg9@40 (deep)': Otg[9, 40], 'tg9@100 (deep)': Otg[9, 100], 'tg7@40 (deep)': Otg[7, 40], 'tg7@60 (deep)': Otg[7, 60], 'tr9@60 (deep)': Otr[9, 60], 'tr56@46 (deep)': Otr[56, 46],
          'tg16@45': Otg[16, 45], 'tg6@50': Otg[6, 50], 'tg5@50 (frict)': Otg[5, 50], 'tg5@100 (frict)': Otg[5, 100], 'tg14@54 (marg)': Otg[14, 54], 'tg14@60 (marg)': Otg[14, 60], 'tr11@56 (marg)': Otr[11, 56], 'tr53@45': Otr[53, 45]}
print('standoff distance along retreat path (cm) where depth command reaches zero [depth cmd at the jam position, mm/step]; recorded stuck fingers')
print('%-18s %-14s' % ('state', 'f0,f1') + ''.join('%-18s' % k for k in variants) + 'orig both-closed')
for bn, o in bases2.items():
    row = '%-18s %.3f,%.3f  ' % (bn, o[60], o[61])
    for k, Wd in variants.items():
        s0, x0 = standoff(o, Wd)
        row += '%5.1f [%+5.1f]     ' % (s0, x0)
    s0, x0 = standoff(o, WORIG_, f=(0.0, 0.0))
    row += '%5.1f [%+5.1f]' % (s0, x0)
    print(row)
```