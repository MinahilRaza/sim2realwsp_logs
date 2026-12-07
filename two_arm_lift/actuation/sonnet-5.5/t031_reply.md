HYPOTHESIS: Robot0's joint controller is underdamped in the target (kp = 50, ζ ≈ 0.5). A repair needs added velocity damping on robot0's commands plus a cap on joint 1's speed when its command is saturated, without reducing joint 1's authority at low speed.

The phase-direction idea (a) is not viable. The reach coordinate φ decays far more slowly than joint 1's excess drive: φ is still 0.44 at step 40, when z₁ − 1 is already −1.16. φ also fluctuates by ±0.2 (std 0.19–0.24) in the hold, so a rank-1 correction would inject noise of about 0.4 into joint 1's hold commands. That leaves velocity-based options. Since this is a discrete-time loop (α′ = 0.653, β′ = 0.103), any velocity gain steeper than about (1 + 0.653)/0.103 ≈ 16 would become unstable. A joint-1 speed limiter therefore has to stay below that slope. To compare candidates across all phases, not just the contact-free reach, I'll use a one-step emulation check on every recorded state, from both environments, in each phase. For each candidate I compute the next-step joint velocity it would produce under target dynamics, v′ = 0.653·v + 0.103·a′, and compare it with what the original policy produces under training dynamics, 0.454·v + 0.0878·a. A good fix keeps this error small in the reach and in the grasp, lift and hold. Candidates:
- R0: unedited policy;
- V1: linear damping with s = 0.85 and c = −1.93;
- V2: V1 plus a joint-1 scale of 0.28;
- D1: V1 with a joint-1 scale of 0.5 and a speed limiter (v0 = 0.06, K = 8);
- D2: V1 with a joint-1 limiter (v0 = 0.03, K = 12);
- the ideal, as a floor.

```python
AL_T,BE_T=disc(50,1.05)[1,1],disc(50,1.05)[1,2]*0.05
AL_G,BE_G=disc(50,0.525)[1,1],disc(50,0.525)[1,2]*0.05
print('train alpha,beta %.3f %.4f  target %.3f %.4f'%(AL_T,BE_T,AL_G,BE_G))
def lim(v,v0,K): return -K*(v-v0*np.tanh(v/v0))
def cand_act(o, kind):
    z=zfun(W0,o); a=np.clip(z,-1,1); v=o[:,40:47]; z0=z[:,0:7]
    if kind=='R0': return a
    if kind=='ideal': a[:,0:7]=np.clip(0.851*np.clip(z0,-1,1)-1.93*v,-1,1); return a
    s=np.full(7,0.851); f=-1.93*v
    if kind=='V2': s[1]=0.28
    if kind=='D1': s[1]=0.5; f[:,1]+=lim(v[:,1],0.06,8)
    if kind=='D2': f[:,1]+=lim(v[:,1],0.03,12)
    a[:,0:7]=np.clip(s*z0+f,-1,1); return a
phases={'reach0-25':(0,25),'grasp25-60':(25,60),'lift60-120':(60,120),'hold150+':(150,500)}
for envnm,d in [('train-states',tr),('target-states',tg)]:
    print(envnm)
    for kind in ['R0','V1','V2','D1','D2','ideal']:
        row=[]
        for ph,(a_,b_) in phases.items():
            o=d['obs'][:,a_:b_].reshape(-1,119).astype(np.float64); v=o[:,40:47]
            a_ref=np.clip(zfun(W0,o),-1,1)[:,0:7]; vref=AL_T*v+BE_T*a_ref
            ac=cand_act(o,kind)[:,0:7]; vc=AL_G*v+BE_G*ac
            e=np.abs(vc-vref); row.append('%s all %.4f j1 %.4f'%(ph,e.mean(),e[:,1].mean()))
        print('  %-6s'%kind,' | '.join(row))
```