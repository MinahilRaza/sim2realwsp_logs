HYPOTHESIS: The network's lift trigger is mainly a "robot0 fingers have stopped" detector on the finger-velocity input plus arm/time cues; the half-speed target gripper makes slowly closing fingers read as stopped, so robot0 lifts before the fingers close on the handle; recalibrating the finger-velocity reading (×3 on 30 detector units, ×2 on 14 dual-function units) fixes the lift timing with small side effects.

The two-tier edit is saved and verified (only W0 columns 67-68 in 44 rows and the matching b0 entries changed). Two remaining checks: (1) coordination — robot1 must also wait, otherwise it would tilt the pot by lifting alone; I compare robot1's pre-contact joint-1 sums under the edit with the original on the target windows (and check robot1's post-contact lift output); (2) consistency on training — in training episodes where robot0's fingers happened to close slowly (long command-to-closed lag, e.g. seed 7 with 17 steps) the edit should likewise reduce the premature lift, and in ordinary training closings change little. I report these numbers and then finalize.

```python
Wf={n: load(n) for n in NAMES}
def pre_sum_generic(obs,T,Wd,comp,start_off=6):
    out=[]
    for e in range(obs.shape[0]):
        c=int(T.close0[e]); ct=contact_step(obs,e,T)
        if c<0 or ct<0 or ct-c<=start_off: out.append(np.nan); continue
        out.append(act(Wd,obs[e][c+start_off:ct])[:,comp].sum())
    return np.array(out)
for nm,Wd in [('orig',W),('A3B2',Wf),('uniform2.5',edit_qvel(2.5))]:
    s0=pre_sum_generic(tg['obs'],T_tg,Wd,1); s1=pre_sum_generic(tg['obs'],T_tg,Wd,9)
    t0=pre_sum_generic(tr['obs'],T_tr,Wd,1); t1=pre_sum_generic(tr['obs'],T_tr,Wd,9)
    p0=np.nanmean(postcontact_sum(tr['obs'],T_tr,Wd,1)); p1=np.nanmean(postcontact_sum(tr['obs'],T_tr,Wd,9))
    print(f'{nm:11s}: TARGET pre-contact j1 sum robot0 {np.nanmean(s0):5.2f} robot1 {np.nanmean(s1):5.2f} | TRAIN robot0 {np.nanmean(t0):5.2f} robot1 {np.nanmean(t1):5.2f} (frac r0<-2: {(t0<-2).mean():.2f}) | TRAIN post-contact 6-step lift robot0 {p0:5.2f} robot1 {p1:5.2f}')
# training episodes with long lag (slow closure) vs normal
lag=T_tr.fing0-T_tr.close0
long=[e for e in range(100) if lag[e]>=10 and T_tr.close0[e]>0]; print('train eps with lag0>=10:', long)
for e in long:
    c=int(T_tr.close0[e]); ct=contact_step(tr['obs'],e,T_tr)
    if ct<0 or ct-c<=6: continue
    a0=act(W,tr['obs'][e][c+6:ct])[:,1].sum(); a1=act(Wf,tr['obs'][e][c+6:ct])[:,1].sum()
    print(f'  ep {e}: lag {lag[e]}, pre-contact j1 sum orig {a0:5.2f} -> edit {a1:5.2f}; success {tr["success"][e]}, grasp0 frac hold {ph_tr[e][150:,2].mean():.2f}')
```