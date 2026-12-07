HYPOTHESIS: premature, high closing is the one cause behind most target-specific losses. Drop rates rise from about 6% at closing gz ≥ −1.5 cm to 30% at gz ≤ −2 cm, and the lift with the cube tilted by more than 6° drops 33–40% of the time. So the first intervention is a gate that postpones closing until the eef has descended to gz ≥ −1.5 cm. The second is a gate that reopens the gripper when it is closed or half-closed with the cube more than 2.5 cm below it, which is the stuck or miss condition.

These are hand-built gates, so I'd class them as a fallback override. Before writing them into units I need to check the safe operating region from the data. I'll compute the distribution of gz in genuinely held states, how many recorded steps each gate condition would fire on in train and target, and which units are cheapest to repurpose, by the change in actions when a unit is replaced by its mean.

```python
fs_all_tr = (TR_O[:,:,56]-TR_O[:,:,57])*1000; fs_all_tg=(TG_O[:,:,56]-TG_O[:,:,57])*1000
gz_tr = TR_O[:,:,9]*100; gz_tg = TG_O[:,:,9]*100
held_tr = (TR_O[:,:,2]>0.84)&(fs_all_tr>30)&(fs_all_tr<65); held_tg=(TG_O[:,:,2]>0.84)&(fs_all_tg>30)&(fs_all_tg<65)
print('gz in held states (cm) pcts [0.1,1,5,50,95,99]: train', np.percentile(gz_tr[held_tr],[0.1,1,5,50,95,99]).round(2), ' target', np.percentile(gz_tg[held_tg],[0.1,1,5,50,95,99]).round(2))
for thrA in [-1.5,-1.0,-2.0]:
    A_tr_ = (fs_all_tr>72)&(gz_tr<thrA); A_tg_=(fs_all_tg>72)&(gz_tg<thrA)
    A_tr_[:,:30]=False; A_tg_[:,:30]=False
    print(f'gate A (fs>72 & gz<{thrA}) steps: train {A_tr_.sum()} in {A_tr_.any(1).sum()} eps; target {A_tg_.sum()} in {A_tg_.any(1).sum()} eps; orig a7>0 on those: train {np.mean(TR_A[:,:,7][A_tr_]>0):.2f}')
for thrB in [-2.0,-2.5,-3.0]:
    B_tr_ = (fs_all_tr<62)&(gz_tr<thrB); B_tg_=(fs_all_tg<62)&(gz_tg<thrB)
    B_tr_[:,:30]=False; B_tg_[:,:30]=False
    print(f'gate B (fs<62 & gz<{thrB}) steps: train {B_tr_.sum()} in {B_tr_.any(1).sum()} eps; target {B_tg_.sum()} in {B_tg_.any(1).sum()} eps; of which in eps ending success: train {TR_S[B_tr_.any(1)].mean():.2f}; steps while held (cube z>.84): {(B_tr_&(TR_O[:,:,2]>0.84)).sum()}')
print('clip_obs', NORM['clip_obs'], 'eps', NORM['epsilon'])
# unit influence: replace unit by its mean, measure mean|da| over a train sample
rs = np.random.default_rng(1); idx = rs.choice(50000, 6000, replace=False)
Xs = normalize(TR_O.reshape(-1,60)[idx]); a_ref, h0s, h1s = act_x(Xs)
inf0=np.zeros(256); inf1=np.zeros(256)
for j in range(256):
    h0m=h0s.copy(); h0m[:,j]=h0s[:,j].mean(); h1=np.tanh(h0m@W['W1'].T+W['b1']); a=np.clip(h1@W['W2'].T+W['b2'],-1,1); inf0[j]=np.abs(a-a_ref).mean()
    h1m=h1s.copy(); h1m[:,j]=h1s[:,j].mean(); a=np.clip(h1m@W['W2'].T+W['b2'],-1,1); inf1[j]=np.abs(a-a_ref).mean()
print('layer0 least influential units:', np.argsort(inf0)[:8], np.sort(inf0)[:8].round(4), ' median', np.median(inf0).round(4))
print('layer1 least influential units:', np.argsort(inf1)[:8], np.sort(inf1)[:8].round(4), ' median', np.median(inf1).round(4))
```