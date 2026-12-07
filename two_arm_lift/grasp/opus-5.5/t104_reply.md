HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed. The fingers therefore reach the handle bar about 4 steps later than in training (median modelled contact lag +4, real twin delay +3.5 to +5) while the arm lift stays on schedule. The fix is to anticipate by that contact delay.

The per-episode contact metric changes the ranking. Its threshold is each training twin's real gap when grasp0 first holds (median 0.032), and its reference is the twin's real contact time. On it, best_3 over-anticipates: median −2 steps, −4 for negative yaw, and 25% of episodes more than 5 steps early, against a 6% noise floor for the original. The unit-17 term adds lead exactly where none is needed, and it never helped hover, because hover only occurs at positive yaw where unit 17 is silent. The single 202/31 "not-yet-grasped near the handle" gate at 0.30-0.35 is centred (median 0, 61-62% within ±2 steps) for both yaw signs. So the two-term design was an artefact of calibrating to full closure (gap 0.03) instead of bar contact. Now I will set the amplitude from physics and not by scanning. The required lead is the original's median contact lag. The offset equivalent is the median rise of the original a7 pre-activation over that many steps before its own close onset. I then build the single-gate edit at that amplitude and run the full check set before saving.

```python
req_lead = int(np.round(np.nanmedian(LC['orig'])))
rises = []
for e in range(100):
    if on[e] > req_lead+2:
        p = pre_out(W_orig, obs_tr[e, on[e]-req_lead:on[e]+1][None])[0,:,7]
        rises.append(p[-1]-p[0])
rises=np.array(rises); amp_phys = float(np.median(rises))
print('required lead (steps):', req_lead, '| a7 pre-activation rise over that window before onset: median', round(amp_phys,3), 'IQR', np.percentile(rises,[25,75]).round(3), 'n', len(rises))
Wp = two_term(amp_phys,17,0)
lg=lag_contact(Wp); v=~np.isnan(lg); f=lambda m,lo_,hi_: np.mean((lg[m]>lo_)&(lg[m]<=hi_))
print('contact lag bins', [round(f(v,lo_,hi_),2) for lo_,hi_ in bl], 'median', np.nanmedian(lg), '| hover <-5', round(f(v&hov_ep,-1e9,-5.5),2), 'nonhover <-5', round(f(v&~hov_ep,-1e9,-5.5),2), '| y<0/y>0 median', np.nanmedian(lg[yrel<0]), np.nanmedian(lg[yrel>=0]))
ea,la,ok,_=per_ep(Wp); h=hz_at_close(Wp,obs_tr); htg=hz_at_close(Wp,Ot)
print(f'late {la[ok].mean():.2f} early {ea[ok].mean():.2f} | high/mid {np.mean(h<-0.012):.2f}/{np.mean((h>=-0.012)&(h<-0.005)):.2f} hover high {np.mean(h[hov_ep]<-0.012):.2f} | tg-traj high {np.mean(htg<-0.012):.2f} ok {np.mean(htg>=-0.005):.2f}')
full_check('F1g.phys', Wp)
dW = Wp['W2']-W_orig['W2']; db = Wp['b2']-W_orig['b2']
print('changes: W2', [(int(i),int(j),round(float(dW[i,j]),4)) for i,j in np.argwhere(np.abs(dW)>0)], ' b2', [(int(i),round(float(db[i]),4)) for i in np.where(np.abs(db)>0)[0]])
```