"""Run the predeclared 45-job experiment; skip only verified completed runs.

Each process uses one PyTorch thread. CPU process time is recorded separately
from elapsed time because jobs can share the host. Logs are preserved per run.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/policy_gradient.json')
    parser.add_argument('--output',type=Path,default=ROOT/'results/policy_gradient')
    args=parser.parse_args()
    if args.workers<1: parser.error('workers must be positive')
    config=json.loads(args.config.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    jobs=[(env,method,seed) for env in config['environment_ids'] for method in config['methods'] for seed in config['seeds']]
    # Fixed random order to spread algorithms across the run instead of giving
    # one method all cool-machine or warm-machine slots.
    random.Random(2026).shuffle(jobs)
    manifest={'config':config,'workers':args.workers,'job_order':jobs,'status':'running',
              'started_unix':time.time(),'python_executable':sys.executable}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

    def run(job):
        env,method,seed=job
        folder=args.output/env/method/f'seed_{seed}'
        folder.mkdir(parents=True,exist_ok=True)
        metrics=folder/'metrics.json'
        if metrics.exists():
            previous=json.loads(metrics.read_text())
            if (previous.get('status')=='complete' and previous.get('environment_steps')==config['steps_per_run']
                    and previous.get('checkpoint_reload_verified') and (folder/'model.pt').exists()):
                return job,'already complete'
            raise RuntimeError(f'Incomplete existing run at {folder}; move it before restarting explicitly')
        algorithm='ppo' if method=='ppo_no_gae' else method
        command=[sys.executable,'-m','rl_lab.pg','train','--algorithm',algorithm,'--env',env,
                 '--seed',str(seed),'--steps',str(config['steps_per_run']),
                 '--eval-interval',str(config['validation_interval']),
                 '--eval-episodes',str(config['validation_episodes']),
                 '--test-episodes',str(config['final_test_episodes']),
                 '--stochastic-test-episodes',str(config['stochastic_test_episodes']),
                 '--gae-lambda','0.0' if method=='ppo_no_gae' else '0.95', '--output',str(folder)]
        with (folder/'train.log').open('w') as log:
            completed=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                                     env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
        if completed.returncode:
            raise RuntimeError(f'Failed {job}: see {folder}/train.log')
        score=json.loads(metrics.read_text())['final_test']['mean_return']
        return job,score

    failures=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run,job):job for job in jobs}
        for i,future in enumerate(as_completed(futures),1):
            try:
                job,score=future.result()
                print(f'[{i}/{len(jobs)}] {job}: {score}',flush=True)
            except Exception as error:
                failures.append(str(error))
                print(f'[{i}/{len(jobs)}] ERROR: {error}',flush=True)
    manifest.update(status='failed' if failures else 'complete',failures=failures,ended_unix=time.time())
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if failures: raise SystemExit(1)


if __name__=='__main__': main()
