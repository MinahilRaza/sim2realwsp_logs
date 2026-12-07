HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's height-blind anticipatory close lands in the gable zone. Gripper chatter that narrows the finger gap next to the shorter carton adds bump-triggered early closes. The gate holds the fingers fully open until 2 cm below the top, which addresses both.

The last block failed on a pandas name clash: `dsp.shift` is a DataFrame method, not my column, so every filter came back empty. The probe values themselves were computed. I am rerunning only the summary with column indexing.

The question is unchanged. For onset states above the gate threshold, once the collision transient decays (zero joint velocity and acceleration, fingers fully open and still), does the gated policy intend to descend? Mostly negative dz would mean a bump above the threshold resolves into further descent and then a body-level close rather than a hover.

```python
dsp = dsp.rename(columns={'shift':'sh'})
for env_ in ['tr','tg']:
    for sh in (0.0,-0.01):
        d_ = dsp[(dsp.env==env_)&(dsp.sh==sh)&(dsp.s>-0.02)]
        if len(d_)==0: print(env_, sh, 'none'); continue
        print(f'{env_} shift {sh}: gate-on onset states n={len(d_)}  intended dz pct10/50/90 {np.percentile(d_.dz,[10,50,90]).round(1)}  frac descending {np.mean(d_.dz<0):.2f}')
print(dsp[(dsp.env=='tg')&(dsp.sh==0.0)].round(3).to_string())
```