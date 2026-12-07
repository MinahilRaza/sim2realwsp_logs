HYPOTHESIS: robot0's gripper command ramp in the target runs at about half speed (r = 0.111 against 0.211), so its fingers reach the handle about 7 steps after the policy's state-driven lift/pull begins. Shifting robot0's close decision earlier by a calibrated threshold shift on a[7] (anticipation) restores the training timing.

The side-effect check shows a problem with the uniform bias. F1 (δ = 0.6) flips the sign of a[7] on 32% of the pre-close steps in both datasets, not only in the last few approach steps. That would slow robot0's initial opening and leave the gripper partly closed on arrival. It flips only 3.6% of closing-phase steps and 0.8% (training) / 6.3% (target) of hold steps. F2 changes arm actions mainly during the close (about 0.1-0.13 mean |Δa|) and little elsewhere (about 0.01 in hold), so it is benign but weak. Next I will measure how the bias changes the gripper's state when robot0 arrives at the handle. I will run the gripper-only loop from step 0 (c = 0, with the policy's feedback through the finger observations) over the whole approach, with both ramp models. For δ = 0, 0.3, 0.5 and 0.7 I will record the predicted finger gap at 12 steps before and at the original close onset. If the gripper still arrives nearly fully open (gap above about 0.06), the pre-phase flips are harmless dithering; if not, I need a lead that is restricted to the final approach.

```python
def full_loop_gap(Wd, o, r, alpha, tc):
    c=0.0; q=o[0,65]; qd=0.0; qs=[]
    for t in range(0, tc+1):
        oo=o[t:t+1].copy(); oo[0,65]=q; oo[0,66]=-q; oo[0,67]=qd; oo[0,68]=-qd
        a7=np.asarray(policy_act(Wd,oo))[0,7]
        c=np.clip(c+r*np.sign(a7),-1,1); qn=q+alpha*(0.02*(1-c)-q); qd=(qn-q)/0.05; q=qn; qs.append(q)
    return 2*np.array(qs)
for rname,(r,al) in [('TARGET ramp',(0.111,0.263)),('TRAIN ramp',(0.211,0.318))]:
    for dl in [0.0,0.3,0.5,0.7]:
        Wd=edit_bias7(W,dl); G12=[];G0=[]; Gmin=[]
        for e in range(100):
            o=tr['obs'][e]; tc=close_onset(W,o)
            if tc<14: continue
            g=full_loop_gap(Wd,o,r,al,tc); G12.append(g[tc-12]); G0.append(g[tc]); Gmin.append(g[10:tc-12].min() if tc-12>10 else np.nan)
        G12=np.array(G12);G0=np.array(G0)
        print('%s delta %.1f: gap at onset-12 med %.4f p10 %.4f | gap at onset med %.4f p10 %.4f | frac gap(onset)<0.06: %.2f'%(rname,dl,np.median(G12),np.percentile(G12,10),np.median(G0),np.percentile(G0,10),(G0<0.06).mean()))
```