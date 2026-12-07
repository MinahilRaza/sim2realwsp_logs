HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 75 gives a clear winner, and the two-term gate makes physical sense. **F1g 0.35 + unit-17 0.2** gives the full physically derived offset (about 0.55) only while robot0 is actively approaching the handle. When the policy pauses above the handle, unit 17 falls to its holding level and the offset drops to about 0.35.

| | late | early | on-time | hover >1.2 cm high | normal >1.2 cm high |
|---|---|---|---|---|---|
| F1g 0.35 + u17 0.2 | 11.6% | 8.4% | 80% | 14% | 7.8% |
| F1g 0.4 | 11.6% | 10.5% | 78% | 14% | 7.9% |

Compared with F1g 0.4, the combination also performs better on the recorded target episodes:
- **Hover successes:** seeds 1 and 6 stay at grasp height (dz -0.004 / -0.005, against -0.006 / -0.011).
- **Steep-ramp failures:** seed 65 closes 3 steps before lift (instead of exactly at lift), 79 one step before (instead of one after), and 56 one step after (unchanged). The median lag against the training twin falls to 2 steps.
- **Holding** is unchanged (0.1% open commands), and retry opens are 21% (original 27.5%).

The unit-241 variants are rejected because they cause 4-20% open commands while holding.

I will now run the full robustness check on this combination in both environments:
- offset distribution by situation;
- sign flips and open-command fractions by phase;
- that no other action changes.

Then I will save it as the current best. It should add about +0.55 while approaching, about 0 while holding or closed on nothing, and leave every arm action and robot1 unchanged.

```python
Wc=two_term(0.35,17,0.2)
offc_tr=offset(Wc,obs_tr); offc_tg=offset(Wc,obs_tg)
for nm,o,ph,off,on in [('train',obs_tr,ph_tr,offc_tr,base_tr['onset']),('target',obs_tg,ph_tg,offc_tg,base_tg['onset'])]:
    d0=d0of(o); g=gap(o); pre=np.arange(500)[None,:]<np.where(on>=0,on,500)[:,None]
    groups={'approach d0>=.06':pre&(d0>=0.06),'near pre-onset':pre&(d0<0.06),'closing window':closing_window(o,ph,on),'grasp0 & !lift':(~pre)&ph[...,2]&~ph[...,4],
            'hold':ph[...,2]&ph[...,4],'closed on nothing':(~pre)&(g<0.01)&(~ph[...,2]),'post-onset open, no grasp':(~pre)&(g>0.06)&(~ph[...,2])}
    print(f'== {nm}: offset p10/50/90')
    for k,m in groups.items(): print(f'   {k:28s} n={m.sum():6d} {np.percentile(off[m],[10,50,90]).round(2)}')
hov_off=offc_tr[hw]; print('hover windows offset p10/50/90:', np.percentile(hov_off,[10,50,90]).round(2), '| normal lead windows:', np.percentile(offc_tr[nw],[10,50,90]).round(2))
pc_tr=pre_out(Wc,obs_tr); pc_tg=pre_out(Wc,obs_tg)
phase_report(obs_tr,ph_tr,base_tr['pa'],pc_tr,'TRAIN rollouts, F1g0.35+u17 0.2')
phase_report(obs_tg,ph_tg,base_tg['pa'],pc_tg,'TARGET rollouts, F1g0.35+u17 0.2')
print('W2 row 7 changed entries:', np.argwhere(np.abs(Wc['W2']-W_orig['W2'])>0).tolist(), (Wc['W2'][7,[17,31,202]]-W_orig['W2'][7,[17,31,202]]).round(4), 'b2[7] delta', round(float(Wc['b2'][7]-W_orig['b2'][7]),4))
```