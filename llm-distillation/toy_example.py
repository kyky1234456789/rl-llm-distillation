"""Original finite-action illustration. No LLM training or benchmark results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
(ROOT / 'figures').mkdir(exist_ok=True)
q = np.array([0.6, 0.3, 0.1])
p0 = np.array([0.3, 0.4, 0.3])
reward = np.array([0.0, 1.0, 0.2])
ref = np.ones(3) / 3
beta = 0.5
def softmax(z):
    e = np.exp(z-z.max())
    return e / e.sum()
def kl(p, target):
    return np.sum(p * np.log(p / target))
def reverse_grad(p, target):
    return p * (np.log(p / target) - kl(p, target))
def rl_grad(p):
    return p * (reward-p@reward) - beta * reverse_grad(p, ref)
def fd(fn, z, h=1e-5):
    eye = np.eye(len(z))
    return np.array([(fn(z+h*d)-fn(z-h*d))/(2*h) for d in eye])
z0 = np.log(p0)
np.testing.assert_allclose(reverse_grad(p0,q), fd(lambda z: kl(softmax(z),q), z0), atol=1e-9)
np.testing.assert_allclose(rl_grad(p0), fd(lambda z: softmax(z)@reward-beta*kl(softmax(z),ref), z0), atol=1e-9)
opt = softmax(np.log(ref)+reward/beta)
np.testing.assert_allclose(p0@reward-beta*kl(p0,ref), beta*np.log(np.sum(ref*np.exp(reward/beta)))-beta*kl(p0,opt), atol=1e-12)

# A two-step exact-enumeration check of the sequence KL gradient.
# Root probabilities softmax(z[:2]); child probabilities softmax(z[2:4]), softmax(z[4:6]).
qt = [np.array([.7,.3]),np.array([.8,.2]),np.array([.25,.75])]
zz = np.array([.2,-.1,.4,-.2,-.3,.5])
def seq_kl(z):
    ps = [softmax(z[k:k+2]) for k in (0,2,4)]
    return kl(ps[0],qt[0])+sum(ps[0][a]*kl(ps[a+1],qt[a+1]) for a in range(2))
ps = [softmax(zz[k:k+2]) for k in (0,2,4)]
g_seq=np.zeros(6)
for a in range(2):
    for b in range(2):
        probability=ps[0][a]*ps[a+1][b]
        costs=np.array([np.log(ps[0][a]/qt[0][a]),np.log(ps[a+1][b]/qt[a+1][b])])
        g_seq[:2]+=probability*(np.eye(2)[a]-ps[0])*costs.sum()
        g_seq[2+2*a:4+2*a]+=probability*(np.eye(2)[b]-ps[a+1])*costs[1]
np.testing.assert_allclose(g_seq,fd(seq_kl,zz),atol=1e-9)
g_local=np.concatenate([reverse_grad(ps[0],qt[0]),ps[0][0]*reverse_grad(ps[1],qt[1]),ps[0][1]*reverse_grad(ps[2],qt[2])])
assert np.linalg.norm(g_seq-g_local)>1e-4

hist={}
for method in ('Distillation','Reward optimization'):
    z=z0.copy(); values=[]
    for step in range(601):
        p=softmax(z); values.append(p.copy())
        z += .2*(-reverse_grad(p,q) if method=='Distillation' else rl_grad(p))
    hist[method]=np.array(values)
    np.testing.assert_allclose(values[-1], q if method=='Distillation' else opt, atol=1e-4)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#183247','text.color':'#183247','axes.titleweight':'bold'})
fig, ax=plt.subplots(1,2,figsize=(9.1,3.05),layout='constrained')
colors=['#176B87','#D08A35','#6C7C91']
x=np.arange(3); width=.25
for j,(name,vals) in enumerate([('Initial student',p0),('Teacher / KD optimum',q),('RL optimum',opt)]):
    ax[0].bar(x+(j-1)*width,vals,width,color=colors[j],label=name)
ax[0].set(xticks=x,xticklabels=['A: reward 0','B: reward 1','C: reward 0.2'],ylabel='Probability',ylim=(0,.9),title='Different targets produce different policies')
ax[0].legend(fontsize=7,frameon=False,loc='upper left')
for name,c in [('Distillation',colors[0]),('Reward optimization',colors[1])]:
    ax[1].plot(np.arange(601),hist[name]@reward,label=name,color=c,lw=2)
ax[1].axhline(q@reward,color=colors[0],alpha=.5,lw=.8,ls='--')
ax[1].set(xlabel='Exact-gradient updates',ylabel='Expected task reward',ylim=(.25,.85),title='Matching a teacher need not increase reward')
ax[1].legend(frameon=False,fontsize=8)
fig.savefig(ROOT/'figures/toy_comparison.pdf')
fig.savefig(ROOT/'figures/toy_comparison.png',dpi=180)
results={'initial_kl':float(kl(p0,q)),'forward_kl_logit_gradient':(p0-q).tolist(),'reverse_kl_logit_gradient':reverse_grad(p0,q).tolist(),'unregularized_rl_logit_gradient':(p0*(reward-p0@reward)).tolist(),'token_distillation_rewards':np.log(q/p0).tolist(),'rl_optimum':opt.tolist(),'initial_task_reward':float(p0@reward),'teacher_task_reward':float(q@reward),'rl_optimum_task_reward':float(opt@reward),'finite_difference_checks':'passed: local reverse KL, regularized RL, full sequence KL','sequence_vs_local_gradient_gap':float(np.linalg.norm(g_seq-g_local))}
(ROOT/'toy_results.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results,indent=2))
