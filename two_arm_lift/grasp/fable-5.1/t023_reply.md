HYPOTHESIS: The network's lift trigger is mainly a "robot0 fingers have stopped" detector on the finger-velocity input plus arm/time cues; the half-speed target gripper makes slowly closing fingers read as stopped, so robot0 stops descending and starts lifting before the fingers close on the handle (catching it at the fingertips or losing it); amplifying the perceived robot0 finger velocity by k≈2.5 recalibrates the detector.

Seed 73 shows the same cause in its milder form: the target arm stops descending 5 steps early (eef 0.940 vs 0.935) and starts rising while the fingers are at 0.017, so the handle is caught 1.1 cm lower in the fingers (dz −0.016 vs −0.004) with only one pad touching, and slips 100 steps later; the k=2.5 edit turns the premature joint-1 lift actions at steps 39-45 (−0.45, −0.30, −0.37) into "keep descending/hold" (+1, +0.5, +0.5) while leaving the post-contact lift unchanged. Before saving, I compare with a fundamentally different fix: making robot0 close earlier by raising the gripper output bias b2[7] (+0.3, +0.5). I measure how much earlier the sustained close command starts, and how often the edited command would be positive during the approach while the gripper is still >3 cm from the handle (premature closing that would prevent the grasp). I expect the bias fix to buy only 2-3 steps while causing premature closing in a large share of episodes.

```python
def close_onset(a7, start=10):
    for t in range(start,490):
        if (a7[t:t+5]>0).all(): return t
    return -1
for shift in [0.0,0.3,0.5,0.8]:
    Wb={n: W[n].copy() for n in NAMES}; Wb['b2'][7]+=shift
    onsets_tr=[];prem_tr=[];onsets_tg=[];prem_tg=[]
    for e in range(100):
        a=act(Wb,tr['obs'][e]); on=close_onset(a[:,7]); onsets_tr.append(on)
        d0=np.linalg.norm(fld(tr['obs'][e],'gripper0_to_handle0'),axis=1)
        # premature: positive command sustained 3 steps while d0>0.03 before the original close onset
        c=int(T_tr.close0[e]); 
        prem=any((a[t:t+3,7]>0).all() and d0[t]>0.03 for t in range(5, max(c,6)))
        prem_tr.append(prem)
    for j in range(20):
        a=act(Wb,tg['obs'][j]); on=close_onset(a[:,7]); onsets_tg.append(on)
        d0=np.linalg.norm(fld(tg['obs'][j],'gripper0_to_handle0'),axis=1); c=int(T_tg.close0[j])
        prem_tg.append(any((a[t:t+3,7]>0).all() and d0[t]>0.03 for t in range(5, max(c,6))))
    onsets_tr=np.array(onsets_tr); onsets_tg=np.array(onsets_tg)
    print(f'b2[7]+={shift}: train close onset median {np.median(onsets_tr[onsets_tr>0]):.0f} (orig {np.median(T_tr.close0[T_tr.close0>0]):.0f}), premature-close episodes train {np.mean(prem_tr):.2f}, target {np.mean(prem_tg):.2f}; target onset shift mean {np.mean(onsets_tg[onsets_tg>0]-T_tg.close0.values[onsets_tg>0]):.1f} steps')
```