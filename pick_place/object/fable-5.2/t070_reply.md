HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's ballistic approach closes at a height timed for the tall carton, so on the short carton the first touch comes at the top edge and tips or pinches it; far cartons, where the trigger comes late and low, are hit hardest.

The finger-reading grid shows that the moving fingers are the policy's brake. For near cartons with the hand over the carton, a closing-velocity reading turns the forward command from +7 into -10 mm per step and nearly doubles the downward command (-13 to -26); an opening-velocity reading gives +12 forward. The recorded close-and-reopen cycle therefore averages out to a nearly vertical dive, while static open fingers leave a steady forward push of about +7 and a slower descent. For far cartons the forward command is small either way (+2.3) and the dive is strong even with static fingers (-19). So the hold-open gate suits the far cartons, which are the ones failing now, but for near cartons, which succeed now, it removes the brake during a 8-10 cm descent. I need the size of that effect before choosing between keeping the gate as is, limiting how long it holds, or switching to a gap floor that keeps the fingers cycling. I will measure the forward command as a function of forward offset for near-carton states with static open fingers at several heights, to find where the push vanishes and how fast the hand would get there.

```python
def fwd_scan(XB, W, h_t, gap=0.0798, v=0.0, vs=0.85):
    res=[]
    for fwd_t in (0.01, 0.0, -0.01, -0.02, -0.03):
        ff, zz, ss, gr = cmd_at(XB, W, h_t, fwd_t, gap, v, vs); res.append((fwd_t, ff, zz, gr))
    res = np.array(res); sl, ic = np.polyfit(res[:,0], res[:,1], 1)
    return res, -ic/sl, sl/1000
for lab_,XB in (('NEAR',Xnear),('FAR',Xfar)):
    for h_t in (0.11, 0.09, 0.07, 0.055, 0.045):
        res, eq, sl = fwd_scan(XB, Worig, h_t)
        print('%s static open, h %.3f: fwd offset -> cmd fwd / cmd dz: '%(lab_,h_t) + ' '.join('%+.2f:%+5.1f/%+6.1f'%(a,b,c) for a,b,c,_ in res) + ' | zero at fwd %+.2f cm, slope %.2f/step'%(eq*100, sl))
# base states from the high part of near-carton dives (first steps after the policy's own close trigger), for comparison
def base_window(eps, lo, hi):
    X=[]
    for e in eps:
        fm = first_move(tg,e); o = tg['obs'][e].astype(np.float64); h = o[:,51]-o[:,9]
        m = (np.arange(500)<fm-1)&(np.arange(500)>21)&(h>=lo)&(h<hi); X.append(o[m])
    return np.concatenate(X)
Xnear_hi = base_window(near, 0.085, 0.13)
print('near-carton states recorded at h 0.085-0.13: n', len(Xnear_hi), '| recorded gap mean %.3f, fwd mean %+.3f'%((Xnear_hi[:,60]-Xnear_hi[:,61]).mean(), horiz_geom(Xnear_hi)[0].mean()))
for h_t in (0.11, 0.09, 0.07, 0.05):
    res, eq, sl = fwd_scan(Xnear_hi, Worig, h_t, vs=1.0)
    print('NEAR(high-part states) static open, h %.3f: '%h_t + ' '.join('%+.2f:%+5.1f/%+6.1f'%(a,b,c) for a,b,c,_ in res) + ' | zero at fwd %+.2f cm, slope %.2f/step'%(eq*100, sl))
```