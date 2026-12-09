HYPOTHESIS: Two mechanisms. (1) The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity-feedback read-outs (joint velocities, fingertip velocity and the rattling gripper velocity) having too much high-frequency gain for the robot's command path. (2) About 20% of the policy's error correction was delegated to body motion that never happens with the body held fixed. The velocity scaling in C (κ = 0.5) is probably too weak to be robust under the more pessimistic, code-based plant model.

The κ scan shows a consistent trade-off. Lower κ steadily improves the high-band margin under both plant models. Under the code-based model at gain ×1.4: κ = 0.5 gives 1.23, 0.4 gives 1.01, 0.35 gives 0.90, 0.3 gives 0.79. Under the ARX worst case of nine variants: 0.84, 0.69, 0.63, 0.64. The low band stays at 0.43–0.61, a tiny mid-band locus appears below κ = 0.35 (≤0.06), and approach changes stay small (+0.8 to +1.15 cm). I will apply a stated criterion rather than pick by eye: the largest κ, i.e. the smallest change to the network, for which both plant models stay below ~0.9 in every band over all variants (gain ×0.7/1.0/1.4 and 0/1/2 extra steps of delay). So I will extend the code-based model to the delay variants for κ = 0.4, 0.35 and 0.3 and report the worst case per band.

```python
res_k={}
for kv in [0.4,0.35,0.3]:
    Wd=build(kv)
    Jt=jac_W(Wd,S_tg[idx_tg]); Jr=jac_W(Wd,S_tr[idx_tr])
    Ho=H_from_J(S_tg[idx_tg],Jt,fq,0.0218); Hc=H_from_J(S_tr[idx_tr],Jr,fq,0.0218)
    worst={'low':0,'mid':0,'high':0}; worstA={'low':0,'mid':0,'high':0}
    for gs in [0.7,1.0,1.4]:
        for ex in [0,1,2]:
            Gx=Gr*gs*np.exp(-1j*2*np.pi*fq*0.0218*ex)
            for H_ in (Ho,Hc):
                E=loop_code(H_,Gx); Ea=loop_eigs_pert(H_,G_tg,0.0218,gs,ex)
                for b,(lo,hi) in {'low':(0.3,2),'mid':(2,4),'high':(4,10)}.items():
                    worst[b]=max(worst[b],cross_mag(E,lo,hi)); worstA[b]=max(worstA[b],cross_mag(Ea,lo,hi))
    res_k[kv]=(worst,worstA)
    print(f'kv={kv}: code-based worst over 9 variants {dict((k,round(v,2)) for k,v in worst.items())} | ARX worst {dict((k,round(v,2)) for k,v in worstA.items())}')
```