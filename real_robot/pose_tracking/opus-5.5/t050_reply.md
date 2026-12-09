HYPOTHESIS: Two mechanisms. (1) The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity read-outs having too much high-frequency loop gain for the robot's command path; edit A addresses this. (2) A smaller, environment-independent part of the hold offset arises because about 20% of the policy's error correction was delegated to body motion that never happens with the body held fixed. Raising the arm's error read-out so that the arm delivers the full intended correction compensates for this.

The calibration and equilibria point to a factor of about 1.35:
- Calibration: with err5 ×1.25 the arm alone delivers 0.75/0.70/0.76 cm per 1 cm goal shift (x/y/z); with ×1.35, 0.80/0.74/0.80. The original arm + body total was 0.76/0.75/0.85 (mean 0.787). The mean match falls at ≈1.35, because part of the arm's goal response comes through target_b, which I don't scale.
- Goal 3 matters here. A alone leaves its predicted equilibrium at 5.37 cm from the robot states (4.70 from the training state), i.e. at or over the limit even without oscillation. ×1.25 brings it to 4.67/4.08.

Next I will evaluate the combined candidate C = A + err5 ×1.35, without saving yet:
- static equilibria over all training successes, the training failures and the robot goals;
- approach-phase commanded-tip shift and clipping;
- robot loop gain margins under the nine plant variants and the training loop.

C is acceptable if equilibria shrink across the board, the approach shift stays around +1 cm, and every robot loop eigenvalue at phase 0 stays below 1.

```python
WC={k:v.copy() for k,v in Wc.items()}; WC['W0'][:,ERR_COLS]*=1.35
eqA=[];eqC=[]
for e in succ:
    eqA.append(static_equilibrium(Wc,tr['obs'][e,380])[0]); eqC.append(static_equilibrium(WC,tr['obs'][e,380])[0])
eqA=np.array(eqA); eqC=np.array(eqC)
print('TRAIN successes equilibrium (cm): A median %.2f p90 %.2f max %.2f frac>4.5cm %.2f | C median %.2f p90 %.2f max %.2f frac>4.5cm %.2f; C closer in %.2f'%(
    np.median(eqA)*100,np.percentile(eqA,90)*100,eqA.max()*100,(eqA>0.045).mean(),np.median(eqC)*100,np.percentile(eqC,90)*100,eqC.max()*100,(eqC>0.045).mean(),(eqC<eqA).mean()))
fails=[e for e in range(100) if not tr['success'][e] and tr['end_reason'][e]=='time_out']
print('TRAIN failures', fails, 'eq A', [round(static_equilibrium(Wc,tr['obs'][e,380])[0]*100,2) for e in fails], 'eq C', [round(static_equilibrium(WC,tr['obs'][e,380])[0]*100,2) for e in fails])
s='robot goals eq C: '
for gid in [0,1,2,3]:
    es=[e for e in range(20) if tg['goal_id'][e]==gid]; s+=f"g{gid} {np.mean([static_equilibrium(WC,tg['obs'][e,int(tg['length'][e])-5])[0] for e in es])*100:.2f} "
print(s)
approach_effect(WC,tr,range(100),'C TRAIN'); approach_effect(WC,tg,range(20),'C TARGET')
print('clip frac TRAIN %.3f TARGET %.3f'%(clip_frac(WC,tr,range(100)),clip_frac(WC,tg,range(20))))
Jt=jac_W(WC,S_tg[idx_tg]); Jr=jac_W(WC,S_tr[idx_tr])
Ho=H_from_J(S_tg[idx_tg],Jt,fq,0.0218); Hc=H_from_J(S_tr[idx_tr],Jr,fq,0.0218); Hs_cache['C']=(Ho,Hc)
worst=0
for gs in [0.7,1.0,1.4]:
    for ex in [0,1,2]:
        Eo=loop_eigs_pert(Ho,G_tg,0.0218,gs,ex); Ec=loop_eigs_pert(Hc,G_tg,0.0218,gs,ex)
        m=max(cross_mag(Eo,0.3,10),cross_mag(Ec,0.3,10)); worst=max(worst,m)
        if gs==1.0 and ex==0: print(f'C nominal robot loop [low|mid|high] osc [{cross_mag(Eo,0.3,2):.2f}|{cross_mag(Eo,2,4):.2f}|{cross_mag(Eo,4,10):.2f}] calm [{cross_mag(Ec,0.3,2):.2f}|{cross_mag(Ec,2,4):.2f}|{cross_mag(Ec,4,10):.2f}]')
print('C worst robot-loop |lam| at phase 0 over 9 plant variants: %.2f'%worst)
Etr=loop_eigs(H_from_J(S_tr[idx_tr],Jr,fq,0.02),G_tr,0.02); print('C training loop [low|mid|high] %.2f|%.2f|%.2f'%(cross_mag(Etr,0.3,2),cross_mag(Etr,2,4),cross_mag(Etr,4,10)))
```