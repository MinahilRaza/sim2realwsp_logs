HYPOTHESIS: failures in both environments come from closing the gripper while the eef is still too high (bad grasps start at gz ≈ −1.9 to −2.5 cm, clean ones at ≈ −0.4 cm). The target's contact physics turns more of those marginal closes into failures.

Memory is back down to 0.9 GB and the data is loaded as plain arrays. I'll rerun the analysis from the failed block: how the policy decides to close, which inputs drive a7, how a7 depends on gz in the window around closing, and how specific the layer-1 units are to the gripper output.

```python
W = current_weights()
sd = np.sqrt(NORM['obs_var']+NORM['epsilon'])
def hid(x):
    h0=np.tanh(x@W['W0'].T+W['b0']); h1=np.tanh(h0@W['W1'].T+W['b1']); return h0,h1
def act_x(x):
    h0,h1=hid(x); return np.clip(h1@W['W2'].T+W['b2'],-1,1), h0, h1
win=[]; win_meta=[]
for _,r in ci_tr.iterrows():
    t=int(r.t_close)
    for k in range(-12,3):
        if 0<=t+k<500: win.append(TR_O[int(r.ep),t+k]); win_meta.append((int(r.ep),t+k,k))
win=np.array(win); xw=normalize(win); print('window n', len(win))
a0,_,_ = act_x(xw)
print('sd gz(m)', sd[9], 'gx', sd[7], 'gy', sd[8])
for dz in [-0.01,-0.005,0.005,0.01]:
    x2 = xw.copy(); x2[:,9] += dz/sd[9]
    a2,_,_ = act_x(x2)
    print('dgz=%+.3f m  mean da7=%+.3f  mean|da arm|=%.3f  signed da arm='%(dz,(a2-a0)[:,7].mean(),np.abs(a2-a0)[:,:7].mean()), (a2-a0)[:,:7].mean(0).round(3))
gzcm = win[:,9]*100; bins=[-6,-3,-2,-1.5,-1,-0.5,0,0.5,1,3]
b=np.digitize(gzcm,bins)
print('a7 by gz bin (window):', [(bins[i-1], round(float(a0[b==i,7].mean()),2), round(float(a0[b==i,7].std()),2), int((b==i).sum())) for i in range(1,len(bins)) if (b==i).sum()>5])
sens=[]
for i in range(60):
    x2=xw.copy(); x2[:,i]+=1.0; a2,_,_=act_x(x2); sens.append(np.abs(a2-a0)[:,7].mean())
sens=np.array(sens); top=np.argsort(-sens)[:12]
def nm(i):
    for k,v in OBS_FIELDS.items():
        if v.start<=i<v.stop: return f"{k}[{i-v.start}]"
print('top a7-sensitive inputs (per +1sigma):', [(nm(i), round(float(sens[i]),3)) for i in top])
w7 = np.abs(W['W2'][7]); wa = np.linalg.norm(W['W2'][:7],axis=0)
print('frac of a7 weight mass in top 20 h1 units', (np.sort(w7)[::-1][:20].sum()/w7.sum()).round(3), ' median ratio a7/arm weight', np.median(w7/wa).round(3))
print('b2', W['b2'].round(3))
```