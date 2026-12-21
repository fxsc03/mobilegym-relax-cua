"""Summarize actual rollout/update cycles and sampled per-GPU utilisation."""
import argparse, ast, csv, json, re, statistics, tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

TZ=ZoneInfo('Asia/Shanghai')
def read_jsonl(p):
    if not p.exists():return []
    rows=[]
    for l in p.read_text().splitlines():
        try:rows.append(json.loads(l))
        except json.JSONDecodeError:pass  # active append may have an incomplete last row
    return rows

def gpu_window(samples,start,end):
    points=[r for r in samples if r.get('gpu_util') and len(r['gpu_util'])==8]
    sums=[0.0]*8;total=0.;count=0;peak=0.
    interval=statistics.median(b['ts']-a['ts'] for a,b in zip(points,points[1:])) if len(points)>1 else 5.0
    half_width=max(5.0,1.5*interval)/2
    for i,r in enumerate(points):
        t=r['ts'];left=max((points[i-1]['ts']+t)/2,t-half_width) if i else t-interval/2
        right=min((points[i+1]['ts']+t)/2,t+half_width) if i+1<len(points) else t+interval/2
        weight=max(0,min(end,right)-max(start,left))
        if not weight:continue
        count+=1;total+=weight
        for j,v in enumerate(r['gpu_util']):sums[j]+=v*weight
        peak=max(peak,max(r.get('gpu_mem_gb') or [0]))
    per=[round(v/total,2) for v in sums] if total else None
    return {'mean_pct':round(statistics.fmean(per),2) if per else None,'per_gpu_pct':per,
            'samples':count,'covered_s':round(total,2),'peak_gpu_memory_gib':peak}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path);args=parser.parse_args();run=args.run
    actors={};rollouts={};starts={};losses={}
    for line in (run/'train.log').read_text(errors='replace').splitlines() if (run/'train.log').exists() else []:
        match=re.search(r'(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \|',line)
        if not match:continue
        ts=datetime.fromisoformat(match[1]).replace(tzinfo=TZ).timestamp()
        m=re.search(r'event=accounting_start.*?rollout=(\d+)',re.sub(r'\x1b\[[0-9;]*m','',line))
        if m:starts[int(m[1])]=ts
        m=re.search(r'perf (\d+): (\{.*\})',line)
        if m:
            try:d=ast.literal_eval(m[2])
            except (ValueError,SyntaxError):continue
            target=actors if 'train_metric_utils:' in line else rollouts if 'distributed.ray.rollout:' in line else None
            if target is not None:target[int(m[1])]={'ts':ts,'metrics':d}
        m=re.search(r'model:\d+ step (\d+): (\{.*\})',line)
        if m:
            try:losses[int(m[1])]=ast.literal_eval(m[2])
            except (ValueError,SyntaxError):pass
    system=read_jsonl(run/'metrics/system.jsonl');episodes=read_jsonl(run/'episodes.jsonl')
    if not episodes:episodes=[json.loads(p.read_text()) for p in (run/'rollouts').glob('*.json')]
    rows=[];prev_end=None
    for step,a in sorted(actors.items()):
        if step not in starts or step not in rollouts:continue
        end=a['ts'];start=prev_end if prev_end is not None else starts[step];prev_end=end
        am=a['metrics'];rm=rollouts[step]['metrics'];train_s=am.get('perf/train_time',0);rollout_s=rm.get('perf/rollout_time',0)
        rollout_end=rollouts[step]['ts'];train_start=end-train_s
        all_gpu=gpu_window(system,start,end);sampling_gpu=gpu_window(system,starts[step],rollout_end);train_gpu=gpu_window(system,train_start,end)
        row={'step':step+1,'rollout_s':round(rollout_s,2),'train_s':round(train_s,2),
             'actor_forward_backward_s':round(am.get('perf/actor_train_time',0),2),
             'ref_log_probs_s':round(am.get('perf/ref_log_probs_time',0),2),
             'actor_log_probs_s':round(am.get('perf/log_probs_time',0),2),
             'cycle_s':round(end-start,2),'gpu_mean_pct':all_gpu['mean_pct'],
             'rollout_gpu_mean_pct':sampling_gpu['mean_pct'],'train_gpu_mean_pct':train_gpu['mean_pct'],
             'per_gpu_pct':all_gpu['per_gpu_pct'],'gpu_samples':all_gpu['samples'],
             'gpu_coverage_s':all_gpu['covered_s'],'gpu_coverage_fraction':round(all_gpu['covered_s']/max(end-start,1),4),'peak_gpu_memory_gib':all_gpu['peak_gpu_memory_gib'],
             'loss':losses.get(step,{}).get('train/loss'),'grad_norm':losses.get(step,{}).get('train/grad_norm'),
             'start_ts':start,'end_ts':end,'rollout_start_ts':starts[step],'rollout_end_ts':rollout_end,'train_start_ts':train_start,
             'framework_step_s':round(am.get('perf/step_time',0),2)}
        relevant=[r for r in episodes if r.get('mode','train')=='train' and r.get('finished_at') and starts[step] <= datetime.fromisoformat(r['finished_at']).timestamp() <= rollout_end+1]
        row['episodes']=len(relevant)
        row['mean_agent_steps']=round(statistics.fmean(r['steps'] for r in relevant),2) if relevant else None
        row['max_agent_steps']=max((r['steps'] for r in relevant),default=None)
        row['environment_errors']=sum(r.get('env_error') is not None for r in relevant)
        row['context_limit_episodes']=sum('context' in str(r.get('stop_reason','')).lower() for r in relevant)
        rows.append(row)
    dest=run/'metrics';dest.mkdir(exist_ok=True)
    fields=['step','rollout_s','train_s','actor_forward_backward_s','ref_log_probs_s','actor_log_probs_s','cycle_s','gpu_mean_pct','rollout_gpu_mean_pct','train_gpu_mean_pct','peak_gpu_memory_gib','gpu_samples','loss','grad_norm','episodes','mean_agent_steps','max_agent_steps','environment_errors','context_limit_episodes']
    with tempfile.NamedTemporaryFile(mode='w',dir=dest,prefix='.profile-steps-',delete=False,newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
        csv_tmp=Path(f.name)
    csv_tmp.replace(dest/'profile-steps.csv')
    report={'method':{'sampling':'nvidia-smi utilization.gpu, one reading per GPU every 5 s; time-weighted over midpoint intervals; not MFU',
        'train_s':'Relax perf/train_time: logprob work plus actor training; actor_forward_backward_s is perf/actor_train_time',
        'cycle_s':'First actual rollout start to first training perf event; later cycles start at previous training perf event and include weight sync/offload. Startup before the first rollout is excluded.',
        'precision':'Phase event wall times parsed from logs at 1 s resolution; utilisation is sampled, not a continuous hardware trace'},
        'completed_updates':len(rows),'steps':rows,
        'overall_gpu':gpu_window(system,rows[0]['start_ts'],rows[-1]['end_ts']) if rows else None,
        'steady_gpu_excluding_first':gpu_window(system,rows[1]['start_ts'],rows[-1]['end_ts']) if len(rows)>1 else None,'averages':{k:round(statistics.fmean(r[k] for r in rows if r[k] is not None),2) for k in ['rollout_s','train_s','cycle_s','gpu_mean_pct'] if any(r[k] is not None for r in rows)},
        'episodes':len(episodes),'episode_budgets':sorted(set(r.get('max_steps') for r in episodes if r.get('max_steps') is not None)),
        'environment_errors':sum(r.get('env_error') is not None for r in episodes)}
    with tempfile.NamedTemporaryFile(mode='w',dir=dest,prefix='.profile-summary-',delete=False) as f:
        f.write(json.dumps(report,indent=2,ensure_ascii=False)+'\n'); json_tmp=Path(f.name)
    json_tmp.replace(dest/'profile-summary.json')
    print(json.dumps({'completed_updates':len(rows),'averages':report['averages'],'latest':rows[-1] if rows else None,'episodes':len(episodes),'episode_budgets':report['episode_budgets'],'environment_errors':report['environment_errors']},ensure_ascii=False))
if __name__=='__main__':main()
