HYPOTHESIS: a 2-step action delay plus a ~1.25x stiffer joint controller makes the policy's high-gain loop unstable (small-signal modes |λ| 1.12–1.36 at period 7–10), and the arm settles into slow limit cycles that spoil the approach, grasp timing and hold.

The table refutes the naive form of anticipation. Extrapolating the last action (ρ=0.5 or 1) makes the loop worse (reach 1.117 → 1.164 and 1.344), because it adds high-frequency gain. Extrapolating only the momentum (ρ=0: q̂ = q + 0.045·v, v̂ = 0.154·v) helps in every phase (1.117→1.048, 1.226→1.134, 1.360→1.116). Combined with an arm gain near 0.45–0.6 every phase becomes stable (0.84–0.98). Before choosing, I check three things: which joints form the unstable modes, so scaling can be targeted; how the gripper responds to a7 (sign or magnitude, and speed); and what the gripper command does on smoothed (chatter-free) hold states, since a stabilised arm will sit there. If a7 on smooth hold states is often negative, stabilising the arm alone would drop the cube.

```python
def modes(K,R,delay,k=4):
    n=7; N=21+14; 
    Kq,Kv,Kc=K; I=np.eye(n)
    A=np.block([[I,R['Hv']*I,0*I],[0*I,R['Dv']*I,0*I],[0*I,R['Cv']*I,0*I]]); B=np.vstack([R['Ha']*I,R['G']*I,R['Ca']*I])
    M=np.zeros((N,N)); M[:21,:21]=A; M[:21,28:35]=B; M[21:28,:21]=np.hstack([Kq,Kv,Kc]); M[28:35,21:28]=I
    w,V=np.linalg.eig(M); idx=[i for i in np.argsort(-np.abs(w)) if w[i].imag>0.05][:k]
    for i in idx:
        p=np.abs(V[21:28,i]); print('   |l|=%.3f T=%.1f action participation'%(abs(w[i]),2*np.pi/np.angle(w[i])),p/p.max())
for nm in KL: print(nm); modes(KL[nm],RG,2)
# gripper response: train
g=tr['obs'][:,:,56]-tr['obs'][:,:,57]; gv=tr['obs'][:,:,58]-tr['obs'][:,:,59]; a7=tr['actions'][:,:,7]
for e in [1,5]:
    print('ep',e); 
    for t in list(range(0,12))+list(range(78,100)): print('  t',t,'a7 %.2f'%a7[e,t],'width %.4f vel %.4f'%(g[e,t],gv[e,t]),'z %.3f'%tr['obs'][e,t,2],'d %.3f'%np.linalg.norm(tr['obs'][e,t,7:10]))
# a7 on smoothed hold states
h=(trs[:,120:480:10,2]>0.845); so=trs[:,120:480:10][h]
out=policy_forward(weights,so)[5]; print('smoothed train hold: raw a7 pcts 1/5/25/50',np.percentile(out[:,7],[1,5,25,50]),'frac<0',(out[:,7]<0).mean(),'mean arm a',np.clip(out[:,:7],-1,1).mean(0))
print('recorded a7 in same',tr['actions'][:,120:480:10,7][h].mean())
P3=Phi(RG,2,0,AL,BE)
h=(trs[:,40:75,2]>0); so=trs[:,40:75:5].reshape(-1,60); out=policy_forward(weights,so)[5]; print('smoothed 40-75 arm mean',np.clip(out,-1,1).mean(0),' recorded',tr['actions'][:,40:75:5].mean((0,1)))
```