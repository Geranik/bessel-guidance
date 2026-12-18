import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
G='#8a8a8a'; B='#2f6fd6'
d=np.load('unguided.npz'); PI=d['PI']; pend=d['pend']; final=pend.argmax(1)
o=json.load(open('results.json')); fz=json.load(open('results_finer.json'))
T=PI.shape[0]; last=np.load('decision_step.npy')

# Fig 1: trajectories of pi_final + decision step histogram
fig,ax=plt.subplots(1,2,figsize=(9,3.2))
rng=np.random.default_rng(3); idx=rng.choice(len(final),25,replace=False)
for i in idx: ax[0].plot(PI[:,i,final[i]],color=G,lw=0.7,alpha=0.8)
i=idx[0]; ax[0].plot(PI[:,i,final[i]],color=B,lw=1.5)
ax[0].set_xlabel('reverse step (0 = pure noise, 1000 = image)'); ax[0].set_ylabel(r'$\pi_c(x_t)$, c = final class')
ax[0].set_title('Posterior of the final class along 25 paths',fontsize=10)
ax[1].hist(last,bins=40,range=(0,T),color=B,alpha=0.8)
ax[1].set_xlabel('reverse step of the last change of argmax class'); ax[1].set_ylabel('paths')
ax[1].set_title(f'Class is decided mid-way (median step {int(np.median(last))})',fontsize=10)
fig.tight_layout(); fig.savefig('fig_trajectories.png',dpi=170)

# Fig 2: drift coefficient kappa measured vs predicted
lab=['unguided,\nall paths','unguided,\nfinal class','unguided,\nother classes','guidance\nw=1','guidance\nw=2','guidance\nw=4']
pred=[0,1,-1,1,2,4]
meas=[o['P2_kappa_unconditioned'],o['P2_kappa_final'],o['P2_kappa_other'],o['P3_w1']['kappa'],o['P3_w2']['kappa'],o['P3_w4']['kappa']]
fig,ax=plt.subplots(figsize=(7.5,3.4))
x=np.arange(len(lab))
ax.bar(x,meas,width=0.55,color=[G,B,G,B,B,B],alpha=0.85)
from matplotlib.patches import Patch
ax.add_artist(ax.legend(handles=[Patch(color=B,alpha=0.85,label='measured'),plt.Line2D([],[],color='k',lw=2,label='predicted')],frameon=False,loc='upper left',fontsize=9))
ax.scatter(x,pred,marker='_',s=900,color='k',lw=2,zorder=3)
for xi,m in zip(x,meas): ax.text(xi+0.33,m+(0.08 if m>=-0.05 else -0.05),f'{abs(m):.2f}' if abs(m)<0.005 else f'{m:.2f}',ha='left',va='bottom' if m>=-0.05 else 'top',fontsize=9)
ax.axhline(0,color='k',lw=0.6)
ax.set_xticks(x); ax.set_xticklabels(lab,fontsize=8.5)
ax.set_ylabel(r'drift of $\pi_c$ per unit clock, in units of $1/\pi_c$')
ax.set_title(r'Guidance weight $w$ gives drift $w/\pi$: a Bessel process of dimension $2w+1$',fontsize=10)
fig.tight_layout(); fig.savefig('fig_drift.png',dpi=170)

# Fig 3: min law, PIT values should be uniform
fig,ax=plt.subplots(1,2,figsize=(9,3.3))
def ecdf(a,u,**k):
    u=np.sort(u); a.plot(u,np.arange(1,len(u)+1)/len(u),**k)
for a in ax: a.plot([0,1],[0,1],color='k',lw=0.8,ls='--',label='uniform (theory)')
ecdf(ax[0],np.load('u_unguided.npy'),color=B,lw=1.5,label=f"unguided, final class (KS D={o['P4_unguided_KS'][0]:.3f})")
ecdf(ax[0],np.load('u_w1.npy'),color=G,lw=1.5,label=f"guidance w=1 (D={o['P3_w1']['P4_KS'][0]:.3f})")
ax[0].set_title('1000 steps',fontsize=10)
ecdf(ax[1],np.load('u_w4.npy'),color=G,lw=1.5,label=f"w=4, 1000 steps (D={o['P3_w4']['P4_KS'][0]:.3f})")
ecdf(ax[1],np.load('u_fine_w4.npy'),color=B,lw=1.5,label=f"w=4, 4000 steps (D={fz['w4']['KS'][0]:.3f})")
ax[1].set_title('Deviation is time discretisation',fontsize=10)
for a in ax: a.set_xlabel(r'$u = P(\min\pi > m_{\rm obs})$ under the Bessel law'); a.legend(frameon=False,fontsize=8,loc='upper left')
ax[0].set_ylabel('empirical CDF')
fig.tight_layout(); fig.savefig('fig_minlaw.png',dpi=170)
print('ok')
