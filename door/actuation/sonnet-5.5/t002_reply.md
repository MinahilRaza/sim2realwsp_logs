HYPOTHESIS: unknown

The target success rate is 55% against 94% in training (90% on the first 20 matched episodes). That is a big drop, so something differs systematically. Next I'll check the `env` field and compare the matched episodes: which ones fail, how the returns split into reach and turn, and how handle and hinge angles evolve over time. I'll also compare action statistics and the observation distributions between the two environments to find the changed channel.

```python
print(tr['env'], tg['env'])
ts = tr['success'][:20]; gs = tg['success']
print('train succ per ep', ts.astype(int))
print('target succ per ep', gs.astype(int))
print('train ret', np.round(tr['episode_return'][:20]).astype(int))
print('target ret', np.round(tg['episode_return']).astype(int))
# time of first success
def first_succ(isb):
    out=[]
    for e in isb:
        idx=np.where(e)[0]
        out.append(idx[0] if len(idx) else -1)
    return np.array(out)
print('train first succ', first_succ(tr['is_success'][:20]))
print('target first succ', first_succ(tg['is_success']))
# max handle & hinge
O_tr, O_tg = tr['obs'][:20], tg['obs']
h=OBS_FIELDS['handle_qpos']; hi=OBS_FIELDS['hinge_qpos']
print('max handle tr', np.round(np.abs(O_tr[:,:,13]).max(1),2))
print('max handle tg', np.round(np.abs(O_tg[:,:,13]).max(1),2))
print('max hinge tr', np.round(O_tr[:,:,6].max(1),2))
print('max hinge tg', np.round(O_tg[:,:,6].max(1),2))
# differences in obs distributions
diff = []
for name, sl in OBS_FIELDS.items():
    a = O_tr[:,:,sl].reshape(-1, sl.stop-sl.start); b = O_tg[:,:,sl].reshape(-1, sl.stop-sl.start)
    print(name, 'tr mean', np.round(a.mean(0),3)[:4], 'tg mean', np.round(b.mean(0),3)[:4], 'tr std', np.round(a.std(0),3)[:4], 'tg std', np.round(b.std(0),3)[:4])
```