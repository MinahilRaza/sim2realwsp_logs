HYPOTHESIS: The policy's response from joint motion to joint command rises steeply with frequency through its velocity inputs: for wr1 |H| ≈ 13 rad/rad at 5 Hz (qd pathway ≈ 10), versus ≈ 0.8 at 1 Hz. This high-frequency "anticipation" gain was tolerable with the training actuation path but makes the real command path (`predict(0.2)` → 10 Hz SDK trajectories, extra lag) oscillate at 4–5 Hz near the goal.

The linearised policy explains the needed loop gain. At ~5 Hz, wr1's |H·half| = 12.9 with phase −50°. Combined with the measured robot plant (gain ≈ 0.06, phase ≈ −280°), the loop product is ≈ 0.8 at ≈ +30°, close to the oscillation condition. The high-frequency gain comes almost entirely from the qd pathway (wr1: 10.2 at 5 Hz) and the tip_vel pathway (proximal joints: 2.6–4.9). The q and err pathways are below 0.4 at 5 Hz and dominate near 1 Hz. Before choosing an edit, I need the plant's frequency response in each environment across frequencies, not just at the oscillation frequency. I will fit simple per-joint ARX models (q from past q and commanded θ) to the target logs and to the training rollouts; these are models of the data, not of the weights. Then I will compare gain and phase at 0.5–8 Hz. If the robot plant has notably more phase lag in the 3–6 Hz band than training, the velocity-anticipation gain is the mismatched component, and scaling it down is a justified fix.

```python
def arx_fit(th_list, q_list, na=3, nb=12):
    X=[];Y=[]
    for th,q in zip(th_list,q_list):
        n=len(q)
        for t in range(max(na,nb),n):
            X.append(np.r_[q[t-na:t][::-1], th[t-nb:t+1][::-1]]); Y.append(q[t])
    X=np.array(X); Y=np.array(Y)
    c,*_=np.linalg.lstsq(X,Y,rcond=None)
    return c[:na], c[na:]
def arx_freq(a,b,f,T):
    z=np.exp(-1j*2*np.pi*f*T)
    num=sum(b[j]*z**j for j in range(len(b))); den=1-sum(a[i]*z**(i+1) for i in range(len(a)))
    return num/den
# target: theta_des row k -> arm_q row k+1 (end of step k)
tg_th={j:[] for j in range(6)}; tg_q={j:[] for j in range(6)}
for k in range(20):
    dfk=logs[k]; th=dfk[[f'policy_arm_des[{i}]' for i in range(6)]].values[:-1]; q=dfk[[f'arm_q[{i}]' for i in range(6)]].values[1:]
    ok=np.isfinite(th).all(1)&np.isfinite(q).all(1); th=th[ok]; q=q[ok]
    for j in range(6): tg_th[j].append(th[:,j]); tg_q[j].append(q[:,j])
tr_th={j:[] for j in range(6)}; tr_q={j:[] for j in range(6)}
for e in range(100):
    L=int(tr['length'][e]); a=np.clip(tr['actions'][e,:L,:6],-1,1); th=center+a*half; q=tr['arm_q'][e,:L]
    for j in range(6): tr_th[j].append(th[:,j]); tr_q[j].append(q[:,j])
fr=np.array([0.5,1,2,3,4,5,6,8])
G_tg={}; G_tr={}
for j in range(6):
    a,b=arx_fit(tg_th[j],tg_q[j]); G_tg[j]=(a,b)
    a2,b2=arx_fit(tr_th[j],tr_q[j]); G_tr[j]=(a2,b2)
    gt=arx_freq(a,b,fr,0.0218); gr=arx_freq(a2,b2,fr,0.02)
    print(names6[j],'TG |G|',np.round(np.abs(gt),3),'ph',np.round(np.angle(gt,deg=True)))
    print('    ','TR |G|',np.round(np.abs(gr),3),'ph',np.round(np.angle(gr,deg=True)))
```