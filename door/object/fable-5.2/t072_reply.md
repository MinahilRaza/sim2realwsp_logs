HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The fine carving confirms the tip estimate: every 1 mm slice from -15 mm outward is 100% swept by the target hand, the swept fraction falls through 89%, 77%, 61%, 35% at -17, -18, -19, -21 mm and reaches the 25% background by -23 mm, while training stays at 2-15% throughout. So the tip lies between about -23 and -19 mm, consistent with -20 mm (lever length 0.105 m, 0.7 times nominal), and a 45 mm shift is right; if anything the tip is slightly further in, which errs on the safe side for the finger passing the tip. The background also shows the top 5-7 mm of the lever cross-section is swept everywhere in the target, so the lever is also lower on top (half-height about 14 mm instead of 20 mm), which the policy compensates by pressing further down, as target episode 1 shows. Next I want to understand the 5 training failures that never turn the handle, because the same failure mode will carry over to the target at a similar or higher rate under the edit, and knowing which geometric quantity goes wrong tells me which margin matters most. I will print the finger and handle time series for those episodes next to a few successes.

```python
def ep_trace(D, i, ts):
    f1, f2, xdir, A_ = finger_tracks(D, i); o = D['obs'][i]
    rows = []
    for t_ in ts:
        rows.append(f"   t={t_:3d} q={o[t_,13]:+.3f} h={o[t_,6]:+.3f} hand(x,y,z)=({loc_tr[i,t_,0]*1e3:+6.1f},{loc_tr[i,t_,1]*1e3:+6.1f},{loc_tr[i,t_,2]*1e3:+6.1f}) f1(x,y,z)=({f1[t_,0]*1e3:+6.1f},{f1[t_,1]*1e3:+6.1f},{f1[t_,2]*1e3:+6.1f}) f2y={f2[t_,1]*1e3:+6.1f} gap={(o[t_,60]-o[t_,61])*1e3:5.1f} grip_cmd={np.asarray(D['actions'])[i,t_,7]:+.2f}")
    return "\n".join(rows)
ts_show = [30, 36, 40, 44, 48, 52, 56, 60, 66, 72, 80, 90, 110, 150, 250, 499]
for i in [34, 49, 56, 78, 9]:
    print(f"--- TRAIN FAIL ep {i} (yaw {yaw_ep[i]:+.3f}, x0 {x0_tr[i,0]:+.1f}), qmax {obs_trn[i,:,13].max():.2f}, qmin {obs_trn[i,:,13].min():.2f}")
    print(ep_trace(TR, i, ts_show))
for i in [0, 3]:
    print(f"--- TRAIN SUCCESS ep {i} (yaw {yaw_ep[i]:+.3f}, x0 {x0_tr[i,0]:+.1f})")
    print(ep_trace(TR, i, ts_show[:12]))
```