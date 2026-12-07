```python
mu = NORM['obs_mean']; sd = np.sqrt(NORM['obs_var'] + NORM['epsilon'])
def nv(o): return (o[..., 35:42]-mu[35:42])/sd[35:42]
scale = 1.3889
for e,t in [(10,60),(15,55),(2,48)]:
    o = tg['obs'][e,t]; P = nearest_pool(o, 40)
    print(f'\nep{e} t={t}: scaled target jv (norm units):', np.round(nv(o)*scale,2))
    print('   pool mean:', np.round(nv(P).mean(0),2), ' pool std:', np.round(nv(P).std(0),2))
    print('   raw target vel rad/s:', np.round(o[35:42],3), ' |v|=%.3f'%np.linalg.norm(o[35:42]), ' pool |v| mean %.3f'%np.linalg.norm(P[:,35:42],axis=1).mean())
    print('   acc target (raw):', np.round(o[42:49],2), ' pool acc mean:', np.round(P[:,42:49].mean(0),2), 'std', np.round(P[:,42:49].std(0),2))

# time series around approach: ep10 target vs train ep10
fig, axs = plt.subplots(3,2, figsize=(14,10))
for row,(e,t) in enumerate([(10,60),(15,55),(2,48)]):
    for col,(name,D) in enumerate([('target',tg),('train',tr)]):
        ax = axs[row,col]; o = D['obs'][e]
        T = np.arange(0,180)
        for j in range(7): ax.plot(T, o[T,35+j], label=f'j{j}')
        ax.plot(T, (o[T,51]-o[T,9]), 'k--', lw=2, label='dz')
        ax.plot(T, 0.5*(a_tg_o if name=='target' else a_tr_o)[e,T,7], 'k:', label='a7/2')
        if name=='target': ax.axvline(t, color='r')
        ax.set_title(f'{name} ep{e}'); ax.set_ylim(-1,1)
        if row==0 and col==0: ax.legend(ncol=5, fontsize=7)
plt.tight_layout(); plt.savefig('/work/vel_approach.png', dpi=80)
# quantify oscillation: sign changes of joint velocities during approach (before first grasp) in target vs train
def signchanges(D, A):
    out=[]
    for e in range(D['obs'].shape[0]):
        g = D['phase_first_step'][e,1]; g = 150 if g<0 else g
        v = D['obs'][e,10:g,35:42]
        sc = (np.sign(v[1:])*np.sign(v[:-1])<0).sum()/(g-10)
        out.append(sc)
    return np.array(out)
print('\nvel sign changes per step during approach: target mean %.3f  train mean %.3f'%(signchanges(tg,a_tg_o).mean(), signchanges(tr,a_tr_o).mean()))
# action sign changes (joint commands) during approach
def asc(D,A):
    out=[]
    for e in range(D['obs'].shape[0]):
        g = D['phase_first_step'][e,1]; g = 150 if g<0 else g
        a = A[e,10:g,:7]; out.append((np.sign(a[1:])*np.sign(a[:-1])<0).sum()/(g-10))
    return np.array(out)
print('joint-command sign changes per step during approach: target %.3f train %.3f'%(asc(tg,a_tg_o).mean(), asc(tr,a_tr_o).mean()))
```