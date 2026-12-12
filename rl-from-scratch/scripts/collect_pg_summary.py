"""Validate every run, evaluate a random baseline, and aggregate seed means."""
import argparse
import json
from pathlib import Path
import sys
import gymnasium as gym
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rl_lab.pg.training import atomic_json


def random_baseline(env_id, episodes=50):
    env=gym.make(env_id)
    returns=[]
    try:
        for i in range(episodes):
            obs,_=env.reset(seed=20000+i)
            env.action_space.seed(90000+i)
            total=0.0
            while True:
                obs,reward,term,trunc,_=env.step(env.action_space.sample())
                total+=float(reward)
                if term or trunc: break
            returns.append(total)
    finally: env.close()
    return {'returns':returns,'mean_return':float(np.mean(returns)),
            'std_return':float(np.std(returns,ddof=1)),'episodes':episodes,
            'environment_seed_base':20000,'action_seed_base':90000}


def collect(folder):
    config=json.loads((ROOT/'configs/policy_gradient.json').read_text())
    summary={'config':config,'groups':[],'random_baselines':{},
             'aggregation':'mean and sample SD across three independent training-seed means; no pooling into 150 independent training replicates'}
    baseline_file=folder/'random_baselines.json'
    baselines=json.loads(baseline_file.read_text()) if baseline_file.exists() else {}
    for env in config['environment_ids']:
        if env not in baselines:
            baselines[env]=random_baseline(env)
            atomic_json(baseline_file,baselines)
        summary['random_baselines'][env]=baselines[env]
        for method in config['methods']:
            runs=[]
            for seed in config['seeds']:
                path=folder/env/method/f'seed_{seed}'/'metrics.json'
                d=json.loads(path.read_text())
                if d['status']!='complete' or d['environment_steps']!=config['steps_per_run']:
                    raise ValueError(f'Incomplete run: {path}')
                if not d['checkpoint_reload_verified'] or len(d['final_test']['returns'])!=config['final_test_episodes']:
                    raise ValueError(f'Invalid final test: {path}')
                assert d['config']['seed']==seed and d['config']['env_id']==env
                expected_algorithm='ppo' if method=='ppo_no_gae' else method
                assert d['config']['algorithm']==expected_algorithm
                if method.startswith('ppo'):
                    assert d['config']['gae_lambda']==(0 if method=='ppo_no_gae' else .95)
                assert [p['step'] for p in d['curves']]==[0,25000,50000,75000,100000]
                if not np.isfinite(d['final_test']['returns']).all(): raise ValueError(path)
                runs.append(d)
            scores=np.array([r['final_test']['mean_return'] for r in runs])
            stochastic=np.array([r['stochastic_test']['mean_return'] for r in runs])
            curves=np.array([[c['mean_return'] for c in r['curves']] for r in runs])
            summary['groups'].append({'env_id':env,'method':method,'seeds':config['seeds'],
                'seed_scores':scores.tolist(),'mean_return':float(scores.mean()),'seed_sd':float(scores.std(ddof=1)),
                'stochastic_mean':float(stochastic.mean()),'stochastic_seed_sd':float(stochastic.std(ddof=1)),
                'mean_train_seconds':float(np.mean([r['training_seconds'] for r in runs])),
                'mean_cpu_seconds':float(np.mean([r['training_cpu_seconds'] for r in runs])),
                'mean_optimizer_steps':float(np.mean([r['optimizer_steps'] for r in runs])),
                'curve_steps':[c['step'] for c in runs[0]['curves']],
                'curve_mean':curves.mean(0).tolist(),'curve_seed_sd':curves.std(0,ddof=1).tolist(),
                'discarded_steps':[r.get('discarded_incomplete_episode_steps',0) for r in runs]})
    summary['completed_runs']=len(summary['groups'])*len(config['seeds'])
    summary['total_training_steps']=summary['completed_runs']*config['steps_per_run']
    atomic_json(folder/'summary.json',summary)
    print(f"Validated {summary['completed_runs']} runs / {summary['total_training_steps']:,} training steps")
    for group in summary['groups']:
        print(group['env_id'],group['method'],f"{group['mean_return']:.1f} +/- {group['seed_sd']:.1f}")
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=ROOT/'results/policy_gradient')
    collect(parser.parse_args().results)
