HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the trained arm schedule lifts before robot0's fingers have closed. The repair is an anticipation that restores the training-environment timing of closure relative to the lift.

The head-to-head did not separate best_3 from C2. Their target-trajectory closure times agree within a few steps on most seeds. C2 suppresses more retry-open commands (4.8% of retry states against 2.1%), because the speed unit also responds to upward motion. Both make robot0 close early in the training environment (lag < −6 in 41% / 28% of episodes); that score is reported only and is the expected price of anticipating a slower gripper. (The far-reach gap metric was 1.00 even for the original, so it is broken and I disregard it.) Proxies alone cannot break the tie, so I will check against the reference directly. For each target seed, I compare closure time relative to pot rise in the real training twin with the modelled closure time under each edit on the target trajectory. For the env-caused failures (28, 53, 56, 65, 72, 73, 79), a good fix should move closure toward the twin's timing, and it should not push the successes 0-9 away from theirs. The candidate whose timing best matches the twins, especially for the failures, is the one to keep.

```python
trise_tr = np.array([ (np.where(Otr_[s,:,2]-Otr_[s,0,2]>0.003)[0][0] if (Otr_[s,:,2]-Otr_[s,0,2]>0.003).any() else -1) for s in range(100)])
def real_close(o):
    g=o[:,65]-o[:,66]; op=np.where(g>0.07)[0]
    if len(op)==0: return -1
    c=np.where((g<0.042)&(np.arange(500)>op[0]))[0]; return c[0] if len(c) else -1
cand_tg = {'F1g.35':two_term(0.35,17,0)}
gsF,_ = sim_gripper(cand_tg['F1g.35'], Ot, rg, ag)
def mod_close(gs,e):
    op=np.where(gs[e]>0.07)[0]; c=np.where((gs[e]<0.042)&(np.arange(500)>op[0]))[0] if len(op) else []; return c[0] if len(c) else -1
print('seed tg | twin: close-rise | target orig real | orig mod | best3 | C2 | F1g.35   (all = close - pot rise)')
err = {k:[] for k in ['orig','best3','C2','F1g.35']}
for e in range(20):
    s=int(seeds_t[e]); twin = real_close(Otr_[s]) - trise_tr[s] if trise_tr[s]>=0 else np.nan
    vals = {'orig':cl_tg['orig'][1][e]-trise[e], 'best3':cl_tg['best3'][1][e]-trise[e], 'C2':mod_close(gsC2,e)-trise[e], 'F1g.35':mod_close(gsF,e)-trise[e]}
    rl = real_close(Ot[e])-trise[e]
    print(f'{s:3d} {int(succ_t[e])} | {twin:+5.0f} | {rl:+5d} | ' + ' | '.join(f'{vals[k]:+5d}' for k in vals))
    if not np.isnan(twin) and trise[e]>=0 and abs(twin)<100:
        for k in err: err[k].append((s, vals[k]-twin))
for k in err:
    d=np.array([x[1] for x in err[k]]); dfail=np.array([x[1] for x in err[k] if x[0] in (53,56,65,72,73,79)])
    print(f'{k:7s} |timing - twin|: median all {np.median(np.abs(d)):.1f}  mean signed {d.mean():+.1f} | env-caused failures median abs {np.median(np.abs(dfail)):.1f} signed {np.round(dfail).tolist()}')
```