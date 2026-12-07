HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.4 cm constant bias along the finger axis, because its lateral command weights the arm's own absolute displacement more than the cube's; removing the absolute-y pull and the bias should centre the descent and avoid fingertip-on-cube collisions.

L04 (V1 + finger-gated 0.4 cm shift) centres the predicted descent (settle mean 0.00 cm, slope −0.07 in both environments) while leaving hover vz at/above the base, whereas the ungated shift costs ~0.0003 of hover lift, confirming the gating rationale. Two side effects of V1 need to be understood before I accept it: hover release fraction rises (target 0.27→0.34) and the "open" fraction on empty-closed states drops (0.54→0.30), and the settle predictor shows a tail of states with +1.6–2.7 cm predicted offset. I will decompose V1 into its eef_y-only and joint-only parts to see which causes the hover/recovery changes, quantify the hover gripper command more carefully (mean a7, longest negative run per episode), and inspect the tail states (episode, time to onset, vy curves) to see whether they are quasi-static-predictor artefacts.

```python
Ve = remove_abs_lateral(Wbase, 1, True, False, False)   # eef_y only
Vj = remove_abs_lateral(Wbase, 1, False, True, False)   # joints only
def hover_grip(Wd, o, idxs, dtab):
    runs=[]; means=[]
    for i in idxs:
        t=dtab.t[i]; 
        if pd.isna(t): continue
        s=min(499,int(t)+40); A2=act_w(Wd,o[i,s:500]); means.append(A2[:,7].mean()); runs.append(longest_neg_run(A2[:,7]) if callable(longest_neg_run) else np.nan)
    return np.mean(means), np.max(runs), np.mean(runs)
for Wd,lab in [(Wbase,'base'),(Ve,'eef_y only'),(Vj,'joints only'),(V1,'V1'),(L04,'L04')]:
    s=[]
    for env,Oh in [('tr',O_hover_tr),('tg',O_hover_tg)]:
        a2=act_w(Wd,Oh); s.append('%s vz %.5f rel %.2f' % (env, vz(a2).mean(), (a2[:,7]<0).mean()))
    m_tr=hover_grip(Wd,otr,range(100),dtr); m_tg=hover_grip(Wd,otg,range(20),dtg)
    s.append('a7 mean tr %.2f tg %.2f | longest neg run max tr %d tg %d mean tr %.1f tg %.1f' % (m_tr[0],m_tg[0],m_tr[1],m_tg[1],m_tr[2],m_tg[2]))
    Oe,_=empty_closed_states(otg); ae=act_w(Wd,Oe); s.append('empty a7<0 tg %.2f' % (ae[:,7]<0).mean())
    print('%-11s' % lab, ' | '.join(s))
# tail of settle predictor for L04
fl=lambda O: act_w(L04,O); dyl=settle_dy(fl, Ol); pgl=Ol[:,8]-dyl
tail=np.where(pgl>0.012)[0]; print('L04 tail states (pg>1.2cm):', len(tail), 'episodes:', sorted(set(epl[tail])))
k_in_ep = np.array([np.sum(epl[:n]==epl[n]) for n in range(len(epl))])
print('position within the 3-state window of tail states (0=t-8):', np.bincount(k_in_ep[tail], minlength=3))
for n in tail[:4]:
    O=Ol[n:n+1]; v=[vlat(act_w(L04, move_arm(O,(0,d))))[0,1] for d in grid]
    print('ep %d k=%d cx %.3f cy %.3f g2c_y %.4f g2c_z %.4f  vy curve:' % (epl[n], k_in_ep[n], O[0,0], O[0,1], O[0,8], O[0,9]), np.round(v,4))
```