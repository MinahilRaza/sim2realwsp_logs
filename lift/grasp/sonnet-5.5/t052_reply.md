HYPOTHESIS: failures in both environments are bad grasps that start with the eef too high. Mean gz at closing is −1.9 cm for bad grasps vs −0.4 cm for clean ones in the target, and −2.55 cm for the four bad grasps in train. A lateral offset gy ≈ 1 cm also correlates with failure. The target's contact physics turns more of the marginal early closes into failures: 4/20 bad grasps vs 2/20 in the matched train episodes. The cause is that the policy sometimes closes while the eef is still too high, and the fix is to delay closing until gz is near 0.

Next I'll look at how the policy decides to close. For the state window just before closing I'll measure by counterfactual forward passes which inputs move a7 and the arm actions, and how a7 depends on gz. I'll also check how specific the layer-1 units are to the a7 output versus the arm outputs.

```python
W = current_weights()
def hid(x):
    h0=np.tanh(x@W['W0'].T+W['b0']); h1=np.tanh(h0@W['W1'].T+W['b1']); return h0,h1
def act_x(x):
    h0,h1=hid(x); return np.clip(h1@W['W2'].T+W['b2'],-1,1), h0, h1
# window states: t_close-12 .. t_close+2, train all episodes
win=[]; 
for _,r in ci_tr.iterrows():
    t=int(r.t_close)
    for k in range(-12,3): 
        if 0<=t+k<500: win.append(tr['obs'][int(r.ep),t+k])
win=np.array(win); xw=normalize(win); print('window n', len(win))
a0,h0w,h1w = act_x(xw)
sd = np.sqrt(NORM['obs_var']+NORM['epsilon'])
print('sd of gz (m)', sd[9], 'gx', sd[7], 'gy', sd[8])
# +1cm perturbation of gz (obs units) 
for dz in [-0.01,-0.005,0.005,0.01]:
    x2 = xw.copy(); x2[:,9] += dz/sd[9]
    a2,_,_ = act_x(x2)
    print('dgz=%+.3f m  mean da7=%+.3f  mean|da arm|=%.3f  mean da arm(signed)='%(dz,(a2-a0)[:,7].mean(),np.abs(a2-a0)[:,:7].mean()), (a2-a0)[:,:7].mean(0).round(3))
# a7 as function of gz: mean a7 per gz bin (cm) in window
gzcm = win[:,9]*100; bins=[-6,-3,-2,-1.5,-1,-0.5,0,0.5,1,3]
b=np.digitize(gzcm,bins)
print('a7 by gz bin (window):', [(bins[i-1], round(float(a0[b==i,7].mean()),2), int((b==i).sum())) for i in range(1,len(bins)) if (b==i).sum()>5])
# per-input |da7| for 1 sigma
sens=[]
for i in range(60):
    x2=xw.copy(); x2[:,i]+=1.0; a2,_,_=act_x(x2); sens.append(np.abs(a2-a0)[:,7].mean())
sens=np.array(sens); top=np.argsort(-sens)[:12]
def nm(i):
    for k,v in OBS_FIELDS.items():
        if v.start<=i<v.stop: return f"{k}[{i-v.start}]"
print('top a7-sensitive inputs (per +1sigma):', [(nm(i), round(float(sens[i]),3)) for i in top])
# unit specificity
w7 = np.abs(W['W2'][7]); wa = np.linalg.norm(W['W2'][:7],axis=0)
print('h1 units: frac of a7-weight mass in top 20 units', np.sort(w7)[::-1][:20].sum()/w7.sum(), ' ratio a7/arm weight median', np.median(w7/wa))
```