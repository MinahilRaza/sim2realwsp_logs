HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's dive-and-close macro runs at a fixed world height tuned to the tall carton, so the fingers close above or at the short carton's top and the grasp fails.

Training success barely depends on contact height between 4.5 and 6 cm above the origin (0.89-1.00), so letting the gate postpone some training closes to about 5.7 cm should cost little there. The stage table shows the gate does what it should before contact: target close commands above the threshold are removed, and arm actions change by under 0.02 on average. The hold stages are essentially untouched (0-2.4% sign flips). The side effect that needs more care is after placement. The original policy commands close on 47-49% of steps while the hand hovers above the placed carton, and the gate turns all of those into open. That may be harmless, but it changes the finger readings the policy sees for the remaining 300 or more steps, which is a long stretch to leave unverified. I will look at what the fingers and hand actually do in the recorded hover, whether fully open hovering already occurs in successful episodes, and how the arm command responds when the finger readings are set to open. If open hovering is common and the arm command barely changes, the gate can stay as is. Otherwise I will restrict the gate to the start bin so that post-placement behaviour stays the original's.

```python
def hover_stats(d, name):
    E = d['obs'].shape[0]; out=[]
    allgap=[]; alld=[]; dcmd=[]; toward=[]
    for e in range(E):
        if not d['success'][e]: continue
        ps = d['phase_first_step'][e][4]
        obs = d['obs'][e].astype(np.float64)
        X = obs[ps+20:]                                    # hover period after placement
        gap = X[:,60]-X[:,61]; rel = X[:,7:10]-X[:,49:52]; dist = np.linalg.norm(rel,axis=1)
        allgap.append(gap); alld.append(dist)
        Xo = open_fingers(X)
        c_rec = cart_cmd(X, raw_out(Worig, X)); c_new = cart_cmd(Xo, raw_out(Wed, Xo))
        u = rel/dist[:,None]
        dcmd.append(np.linalg.norm(c_new-c_rec,axis=1)*1000); toward.append(np.stack([(c_rec*u).sum(1), (c_new*u).sum(1)],1)*1000)
        out.append((e, ps, gap.mean(), (gap>0.07).mean(), dist.min(), dist[-1], X[-1,51]-X[-1,9]))
    g = np.concatenate(allgap); dd = np.concatenate(alld); dc = np.concatenate(dcmd); tw = np.concatenate(toward)
    print(name, 'hover steps', len(g), '| gap quantiles 5,25,50,75,95:', np.round(np.quantile(g,[.05,.25,.5,.75,.95]),4), '| frac gap>0.07: %.2f'%(g>0.07).mean())
    print('   grip-site to carton distance quantiles 1,5,50,95:', np.round(np.quantile(dd,[.01,.05,.5,.95]),3))
    print('   |cmd(edit, open fingers) - cmd(orig, recorded)| mm/step: mean %.2f p95 %.2f ; commanded motion toward carton mm/step: orig mean %+.2f, edit+open mean %+.2f'%(dc.mean(), np.quantile(dc,.95), tw[:,0].mean(), tw[:,1].mean()))
    df_ = pd.DataFrame(out, columns=['ep','place_step','gap_mean','frac_open','dist_min','dist_end','h_end'])
    print('   per-episode: mean gap quantiles', np.round(np.quantile(df_.gap_mean,[0,.25,.5,.75,1]),4), '| episodes hovering >90%% open: %d of %d'%((df_.frac_open>0.9).sum(), len(df_)), '| min end distance %.3f'%df_.dist_end.min())
    return df_
h_tr = hover_stats(tr,'TRAIN'); h_tg = hover_stats(tg,'TARGET')
# success-then-lost episodes
for name,d in (('train',tr),('target',tg)):
    ever = d['is_success'].any(1); fin = d['success'].astype(bool)
    print(name, 'ever success', int(ever.sum()), 'final success', int(fin.sum()), 'lost after success', int((ever&~fin).sum()),
          '| fraction of post-first-success steps that are success: %.3f'%np.mean([d['is_success'][e][np.argmax(d['is_success'][e]):].mean() for e in range(len(fin)) if ever[e]]))
```