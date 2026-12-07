HYPOTHESIS: The target carton is shorter (top about 5.7 cm above its origin instead of 7.5 cm), and the policy's timed, height-blind finger closing during the dive therefore meets the carton's top edge instead of its sides, so the carton is pinched, tipped or gripped too high and lost.

The timelines give three firm facts. First, the touch depth separates outcomes sharply: failures touch at 1.53 cm below the top or less, successes at 1.75 cm or more. Second, the deepest recorded depth is 3.3 cm, which looks like the palm resting on the carton top; three successes (seeds 6, 8, 9) end there, so being too deep is benign while being too shallow always fails. Third, and worrying for C3, the descent is tied to finger closing. In seed 39 the hand hovers 1.0 cm above the top with open fingers for five steps and only dives once closing starts, and seeds 1 and 4 descend at about 1 mm per step when open against 4–5 mm per step when closing. So a gate that keeps the fingers open until the hand is deep could deadlock: the hand waits for the fingers and the gate waits for the hand. My earlier single-step checks could not see this because they reused joint velocities from a dive already in progress.

I will now run the closed-loop model on the 20 target episodes, starting 22 steps before the recorded first touch, under the original weights (sanity check) and under C3, and report whether and when the gate releases and how deep the hand is then. If the modelled hand stalls above the release depth in a meaningful share of episodes, C3 must be redesigned so that it does not suppress the dive.

```python
def run_cmp(d, eps, t0s, W, T=100, milk_z=None):
    ro_=kin_rollout2(W,d,eps,t0s,T=T,milk_z=milk_z)
    ob=ro_['obs']; top=0.8+TOP_RATIO*(ob[:,:,9]-0.8); dep=(top-ob[:,:,51])*100
    return ro_,dep
eps20=list(range(20)); fms20=np.array([first_move(tg,e) for e in eps20]); t0s20=fms20-1-22
ro_o,dep_o=run_cmp(tg,eps20,t0s20,Worig)
ro_c,dep_c=run_cmp(tg,eps20,t0s20,Wc3)
rows=[]
for i,e in enumerate(eps20):
    o=tg['obs'][e].astype(np.float64); fm=fms20[i]; f_touch=0.5*(o[fm-1,60]-o[fm-1,61]); top=0.8+TOP_RATIO*(o[5,9]-0.8)
    dep_rec=(top-o[fm-1,51])*100
    def touch(ro_,dep):
        hit=np.where(ro_['obs'][i,:,60]<=f_touch+1e-4)[0]
        return (int(hit[0]),dep[i,hit[0]]) if len(hit) else (-1,np.nan)
    ko,do=touch(ro_o,dep_o); kc,dc=touch(ro_c,dep_c)
    pos=np.where(ro_c['act'][i,:,7]>0)[0]; krel=int(pos[0]) if len(pos) else -1
    rows.append((int(tg['seed'][e]),bool(tg['success'][e]),dep_rec,f_touch*1000,ko-22 if ko>=0 else np.nan,do,krel-22 if krel>=0 else np.nan,dep_c[i,krel] if krel>=0 else np.nan,
                 kc-22 if kc>=0 else np.nan,dc,dep_c[i,22],dep_c[i,40],dep_c[i,60],dep_c[i,99],dep_c[i].max(),(ro_c['act'][i,:,7]>0).sum()))
cmp=pd.DataFrame(rows,columns=['seed','succ','rec_touch_depth','f_touch_mm','orig_model_touch_dstep','orig_model_touch_depth','C3_release_dstep','C3_release_depth','C3_touch_dstep','C3_touch_depth','C3_dep@0','C3_dep@+18','C3_dep@+38','C3_dep@+77','C3_max_dep','C3_n_close'])
pd.set_option('display.width',250)
print(cmp.sort_values('succ').round(2).to_string())
# a few full C3 depth traces (every 4th model step) for the failures
for i,e in enumerate(eps20):
    if not tg['success'][e]:
        print('seed %2d C3 depth cm every 4 steps:'%tg['seed'][e],' '.join('%5.1f'%v for v in dep_c[i,::4]),'| c:',' '.join('%4.1f'%v for v in ro_c['c'][i,::8]))
```