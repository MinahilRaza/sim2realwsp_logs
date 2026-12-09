HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz, which causes the sustained oscillation.

The training joint model fits held-out rollouts with velocity R² 0.89-0.999, so both command paths are now described by models fitted to data. Next I will assemble a surrogate closed loop: the policy forward pass, the observation and reference-generator logic rewritten from the shown code, and each fitted arm model, with loop timing as logged. I will then check that it reproduces the recorded behaviour of both environments (high success in training, a 4 Hz limit cycle and failure on the target) before using it to judge any edit; if it does not, I will not rely on it.

```python
CENTER = 0.5*(np.array([-2.618,-3.142,0.0,-2.793,-1.833,-2.880])+np.array([3.142,0.524,3.142,2.793,1.833,2.880]))
HALF = 0.5*(-np.array([-2.618,-3.142,0.0,-2.793,-1.833,-2.880])+np.array([3.142,0.524,3.142,2.793,1.833,2.880]))
LOW, UP = CENTER-HALF, CENTER+HALF
DEF7 = np.array([0.0,-3.14,3.06,0.0,0.0,0.0,0.0])
ORIG = np.array([(0.292,0,0.188),(0,0,0),(0.3385,0,0),(0.40330,0,0.0750),(0,0,0),(0,0,0),(0.11745,0,0.014820)],float)
AXES = (2,1,1,0,1,0,1); TIP=np.array([0.104684,0.0,-0.053345])
def fk_batch(q7, qd7=None):
    B=len(q7); R=np.tile(np.eye(3),(B,1,1)); p=np.zeros((B,3)); jp=[]; ja=[]
    for i,ax in enumerate(AXES):
        p = p + R@ORIG[i]; jp.append(p.copy()); ja.append(R[:,:,ax].copy())
        c,s = np.cos(q7[:,i]), np.sin(q7[:,i]); M=np.tile(np.eye(3),(B,1,1))
        if ax==0: M[:,1,1]=c; M[:,1,2]=-s; M[:,2,1]=s; M[:,2,2]=c
        elif ax==1: M[:,0,0]=c; M[:,0,2]=s; M[:,2,0]=-s; M[:,2,2]=c
        else: M[:,0,0]=c; M[:,0,1]=-s; M[:,1,0]=s; M[:,1,1]=c
        R = R@M
    p = p + R@TIP
    if qd7 is None: return p
    v = np.zeros((B,3))
    for i in range(7):
        v += np.cross(ja[i], p-jp[i])*qd7[:,i:i+1]
    return p, v
def consume(q,v,rem,dur,acc):
    used=np.minimum(rem,dur); return q+v*used+0.5*acc*used*used, v+acc*used, np.maximum(rem-used,0.0)
def adv_ref(q,v,goal,req,vmax,A,dt):
    cap=np.maximum(np.minimum(req,vmax),0.0); one=np.ones_like(q); zero=np.zeros_like(q)
    sv=np.sign(v); pdur=np.maximum(np.abs(v)-cap,0.0)/A; pacc=-sv*A
    apq=q+(v*pdur-0.5*sv*A*pdur*pdur); apv=np.where(np.abs(v)>cap, sv*cap, v)
    stop=apq+apv*np.abs(apv)/(2*A); diff=goal-stop
    fb=np.where(apv!=0.0, np.sign(apv), np.where(goal>=apq, one,-one))
    d=np.where(diff>0,one,np.where(diff<0,-one,fb)); dist=d*(goal-apq); v0=d*apv
    peak=np.sqrt(np.maximum(A*dist+0.5*v0*v0,0.0)); pc=cap>0; pp=np.minimum(peak,cap)
    adur=np.maximum(np.where(pc,(pp-v0)/A,zero),0.0); bdur=np.maximum(np.where(pc,pp/A,zero),0.0)
    ad=(cap*cap-v0*v0)/(2*A); bd=cap*cap/(2*A); safe=np.where(pc,cap,one)
    cdur=np.maximum(np.where(pc&(peak>cap),(dist-ad-bd)/safe,zero),0.0)
    rem=one*dt
    nq,nv,rem=consume(q,v,rem,pdur,pacc); nq,nv,rem=consume(nq,nv,rem,adur,d*A)
    nq,nv,rem=consume(nq,nv,rem,cdur,zero); nq,nv,rem=consume(nq,nv,rem,bdur,-d*A)
    fin=dt>=pdur+adur+cdur+bdur; tq=np.where(pc,goal,apq)
    return np.where(fin,tq,nq), np.where(fin,zero,nv)
def ref_advance(q,v,goal,seconds,h=0.002):
    for _ in range(max(1,int(round(seconds/h)))):
        cap=np.minimum(1.2, np.abs(goal-q)/0.10)
        q,v=adv_ref(q,v,goal,cap,1.2,8.0,h)
    return q,v
def fwd(W, x):
    h = x
    for k in (0,1,2):
        z = h@W[f'W{k}'].T + W[f'b{k}']
        h = np.where(z>0, z, np.expm1(np.minimum(z,0)))
    return h@W['W3'].T + W['b3']
W32 = lambda W: {k:v.astype(np.float32) for k,v in W.items()}
# initial conditions from recorded rollouts
def init_from(D, idx, refs):
    o = D['obs'][idx, 0].astype(np.float64)
    q7 = o[:, OBS_FIELDS['hist5_arm_q_rel']] + DEF7
    qd7 = o[:, OBS_FIELDS['hist5_arm_qd']]
    tgt = o[:, OBS_FIELDS['hist5_target_b']]
    ah = o[:, 150:240].reshape(len(idx),10,9)
    base = o[:, 0:12]
    return dict(q=q7[:,:6], qd=qd7[:,:6], g=q7[:,6], tgt=tgt, ah=ah, **refs)
refs_tg = dict(des=np.stack([tlogs[i]['filt'][0] for i in range(20)]), rq=np.stack([tlogs[i]['ref'][0] for i in range(20)]), rv=np.stack([tlogs[i]['refv'][0] for i in range(20)]))
init_tg = init_from(tg, np.arange(20), refs_tg)
refs_tr = dict(des=np.stack([tr['filtered_goal'][i,0] for i in range(100)]), rq=np.stack([tr['reference_q'][i,0] for i in range(100)]), rv=np.stack([tr['reference_qd'][i,0] for i in range(100)]))
init_tr = init_from(tr, np.arange(100), refs_tr)
for k in refs_tr: init_tr[k]=init_tr[k].astype(float)
for k in refs_tg: init_tg[k]=init_tg[k].astype(float)
NOM_BASE = np.array([0,0,0, 0,0,0, 0,0,-1, 0,0,0.52],float)
def simulate(W, env, init, T=400, noise=0.0, seed=0, phase=0, loop_dt=0.0219, dead=None, tau=None, Ds=None, hold=True, send_every=5, trdelay=2, collect=False):
    rng = np.random.default_rng(seed)
    Wf = W32(W)
    B=len(init['q']); q=init['q'].copy(); v=init['qd'].copy(); tgt=init['tgt']
    des=init['des'].copy(); rq=init['rq'].copy(); rv=init['rv'].copy(); ah=init['ah'].copy()
    hist=None
    dline=[des.copy() for _ in range(trdelay+1)]
    held=np.zeros(B,bool); count=np.zeros(B,int); asum=np.zeros((B,6)); aheld=np.zeros((B,6))
    D = np.zeros((T,B)); S=np.zeros((T,B)); Q=np.zeros((T,B,6)); A=np.zeros((T,B,9)); O=[]
    dd = sol.x[0] if dead is None else dead; tt = sol.x[1] if tau is None else tau; ds = sol.x[2] if Ds is None else Ds
    # real arm state
    seg_t=0.0; seg_q=q.copy(); seg_v=np.zeros_like(q); seg_p=rq.copy(); seg_D=0.196; queue=[]
    t=0.0; dt = loop_dt if env=='tg' else 0.02
    for k in range(T):
        g = init['g'][:,None]
        q7=np.concatenate([q,g],1); v7=np.concatenate([v,np.zeros((B,1))],1)
        qm=q7.copy(); vm=v7.copy()
        if noise>0:
            qm = qm + noise*rng.uniform(-0.005,0.005,qm.shape); vm = vm + noise*rng.uniform(-0.05,0.05,vm.shape)
        tipm, tvm = fk_batch(qm, vm)
        frame = np.concatenate([qm-DEF7, vm, tgt, 5*(tgt-tipm), tvm],1)
        hist = np.tile(frame[:,None,:],(1,6,1)) if hist is None else np.concatenate([hist[:,1:],frame[:,None,:]],1)
        base = np.tile(NOM_BASE,(B,1))
        if noise>0:
            base[:,:6] += noise*rng.normal(0,0.05,(B,6)); base[:,6:9]+=noise*rng.normal(0,0.02,(B,3)); base[:,9:]+=noise*rng.uniform(-0.01,0.01,(B,3))
        obs = np.concatenate([base, hist.reshape(B,-1), ah.reshape(B,-1)],1).astype(np.float32)
        a = np.clip(fwd(Wf, obs),-3,3).astype(np.float64)
        if collect: O.append(obs)
        tip, tv = fk_batch(q7, v7)
        D[k]=np.linalg.norm(tgt-tip,axis=1); S[k]=np.linalg.norm(tv,axis=1); Q[k]=q; A[k]=a
        ah = np.concatenate([ah[:,1:], a[:,None,:]],1)
        arm = a[:,:6]
        if hold:
            dist = np.linalg.norm(tgt-tipm if env=='tg' else tgt-tip,axis=1)
            vmax = np.abs(rv).max(1)
            was = held & (dist<=0.04)
            calm = (~was)&(dist<0.02)&(vmax<1.0)
            ac = np.clip(arm,-1,1)
            count = np.where(calm, count+1, 0); asum = np.where(calm[:,None], asum+ac, 0)
            new = calm & (count>=20)
            mean = asum/np.maximum(count,1)[:,None]
            arm = np.where(was[:,None], aheld, np.where(new[:,None], mean, arm))
            aheld = np.where(new[:,None], mean, aheld); held = was|new
            count = np.where(new,0,count); asum = np.where(new[:,None],0,asum)
        raw_des = CENTER + np.clip(arm,-1,1)*HALF
        des = 0.5*des + 0.5*raw_des
        if env=='tr':
            dline = [des.copy()] + dline[:-1]
            goal = np.clip(dline[trdelay], LOW, UP)
            # reference at 500 Hz, joints as second-order PD followers
            wn = np.array([p[0] for p in pdfit]); z=np.array([p[1] for p in pdfit])
            for s in range(10):
                v = v + 0.002*(wn**2*(rq-q) - 2*z*wn*v); q = q + 0.002*v
                cap=np.minimum(1.2, np.abs(goal-rq)/0.10); rq,rv=adv_ref(rq,rv,goal,cap,1.2,8.0,0.002)
        else:
            goal = np.clip(des, LOW, UP)
            rq,rv = ref_advance(rq,rv,goal,0.02)
            if (k+1+phase) % send_every == 0:
                p,_ = ref_advance(rq,rv,goal,0.2)
                queue.append((t+0.007+dd, p.copy()))
            tnew = t+dt
            while t < tnew-1e-9:
                h=min(0.002, tnew-t)
                while queue and queue[0][0] <= t+1e-9:
                    _,p = queue.pop(0)
                    r,rvv = cubic(seg_q,seg_v,seg_p,seg_D,t-seg_t)
                    seg_t, seg_q, seg_v, seg_p, seg_D = t, r, rvv, p, 0.2*ds
                r,_ = cubic(seg_q,seg_v,seg_p,seg_D,t+h-seg_t)
                al = 1-np.exp(-h/max(tt,1e-4)); qn = q+al*(r-q); v=(qn-q)/h; q=qn; t+=h
    out = dict(D=D,S=S,Q=Q,A=A)
    if collect: out['O']=np.stack(O)
    return out
def score(o, env, dt):
    T=len(o['D']); n=int(round(8.0/dt)); n=min(n,T); w=int(round(1.0/dt))
    ok = (o['D'][n-w:n]<0.05)&(o['S'][n-w:n]<0.20)
    return ok.all(0)
import time
W0orig = Wd
t0=time.time()
otr = simulate(W0orig,'tr',init_tr,T=400,noise=1.0)
print('train surrogate success', score(otr,'tr',0.02).sum(), 'recorded', tr['success'].sum(), 'agreement', (score(otr,'tr',0.02)==tr['success']).mean(), time.time()-t0)
otg = simulate(W0orig,'tg',init_tg,T=int(round(8/0.0219))+1,noise=0.0)
print('target surrogate success', score(otg,'tg',0.0219).sum(), 'of 20')
for i in range(8):
    nrec = min(tg['length'][i], 365)
    d,v,e = dist_speed(tg,i)
    print(i, tg['goal_id'][i], 'rec late d %.3f v %.3f qd std'%(d[nrec-80:nrec].mean(), v[nrec-80:nrec].mean()), np.round(tg['obs'][i,nrec-80:nrec,OBS_FIELDS['hist5_arm_qd']][:,:6] if False else tg['obs'][i,nrec-80:nrec][:,OBS_FIELDS['hist5_arm_qd']].std(0)[:6],2), '\n     sim late d %.3f v %.3f qd std'%(otg['D'][-80:,i].mean(), otg['S'][-80:,i].mean()), np.round(np.diff(otg['Q'][-81:,i],axis=0).std(0)/0.0219,2))
tr_sim_late = [(otr['D'][-50:,i].mean(), tr['obs'][i,350:400][:,OBS_FIELDS['hist5_err5']].mean(0)/5) for i in range(4)]
for i in range(4): print('train goal', i, 'sim late d', np.round(otr['D'][-50:,i].mean(),3), 'rec', np.round(np.linalg.norm(tr['obs'][i,350:400][:,OBS_FIELDS['hist5_err5']]/5,axis=1).mean(),3), 'sim v', np.round(otr['S'][-50:,i].mean(),3))
d_rec = np.array([np.linalg.norm(tr['obs'][i,350:400][:,OBS_FIELDS['hist5_err5']]/5,axis=1).mean() for i in range(100)])
d_sim = otr['D'][350:400].mean(0)
print('late dist: corr', np.corrcoef(d_rec,d_sim)[0,1], 'mean abs diff', np.abs(d_rec-d_sim).mean(), d_rec.mean(), d_sim.mean())
```