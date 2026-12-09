HYPOTHESIS: The failure is a limit cycle from the policy's instantaneous velocity feedback meeting about 50 ms of extra arm lag; the smaller remaining misses are static aiming errors with the body frozen.

The files on disk now equal the rebuild bit for bit, and the headline results are unchanged. One gap remains before reporting: the full stress suite was run on a variant with a slightly weaker aim pitch (0.025) than the saved one (0.03). I will rerun that suite, including friction and extra training delay, on the weights read back from disk, so that every robustness number I quote refers to the actual submission.

```python
final_disk = {n: load(n) for n in NAMES}
suite({'SUBMITTED':final_disk})
for name,(G,rows) in [('far100 (reach > 0.9 m)',(Gf,rf)),('new200',(Gn,start))]:
    ini=make_init(init_tr,G,rows); o=sim_tg2(final_disk, init=ini, idx=np.arange(len(G))); s=score_t(o); d,v=tg_metrics(o)
    oo=simulate_tr(W0orig, init=ini, idx=np.arange(len(G)))
    print(name,'submitted target-surr', int(s.sum()),'/',len(G),'| original in train-surr', int(score_tr(oo).sum()), '| gross', int((d>0.15).sum()))
```