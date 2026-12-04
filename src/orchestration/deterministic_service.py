"""Persistent single-process O4-D deterministic experiment service."""
from __future__ import annotations
import json, shutil, subprocess, time, hashlib, re
from datetime import datetime, timezone
from pathlib import Path
from .deterministic import Candidate, Decision, IMAGE, decide
from .docker_runtime import historical_command
from .download_gate import inspect_download_gate
from .historical_snapshot import build_historical_snapshot
from .orchestrator import MAX_CYCLES, MIN_FREE_BYTES, RunLock, State, atomic_json
import pandas as pd

WAIT_SECONDS=48*3600; EXPERIMENT_SECONDS=5*3600; PHASE_SECONDS=45*60
PLAN=[("D1_E4_internal","LogisticRegression","e4"),("D2_lineups","LightGBM","lineups_historical"),("D3_events","LightGBM","events_historical"),("D4_combined","LightGBM","combined"),("D5_tuning","RandomForest","combined")]

class Service:
 def __init__(self,root:Path):
  self.root=root; self.dir=root/'data'/'experimental'/'orchestration'/'deterministic'; self.state=self.dir/'state.json'; self.control=self.dir/'control.json'; self.lock=self.dir/'service.lock'; self.results=[]
 def write(self,state:str,**more): atomic_json(self.state,{"state":state,"updated_at_utc":datetime.now(timezone.utc).isoformat(),"cycles_completed":len(self.results),"real_execution_enabled":True,"results":self.results,**more})
 @staticmethod
 def sha256(value):
  if not isinstance(value,str) or not re.fullmatch(r'[0-9a-fA-F]{64}',value): raise RuntimeError('invalid_validation_hash')
  return value.lower()
 def validation(self):
  reports=sorted((self.root/'reports'/'experimental_phase_ml'/'o4d_validation').glob('validation_*.json'),key=lambda p:p.stat().st_mtime,reverse=True)
  if not reports: raise RuntimeError('missing_manual_validation')
  report=json.loads(reports[0].read_text(encoding='utf-8-sig'))
  binding=report.get('validation_binding',{})
  if report.get('status')!='passed' or report.get('image')!=IMAGE or not binding: raise RuntimeError('invalid_or_wrong_image_validation')
  image_id=subprocess.run(['docker','image','inspect',IMAGE,'--format','{{.Id}}'],capture_output=True,text=True).stdout.strip()
  runner=hashlib.sha256((self.root/'docker'/'deterministic'/'deterministic_runner.py').read_bytes()).hexdigest()
  service=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
  snapshot=hashlib.sha256((self.root/'src'/'orchestration'/'historical_snapshot.py').read_bytes()).hexdigest()
  if binding.get('image_id')!=image_id or self.sha256(binding.get('runner_sha256'))!=runner.lower() or self.sha256(binding.get('service_sha256'))!=service.lower() or self.sha256(binding.get('snapshot_sha256'))!=snapshot.lower(): raise RuntimeError('stale_validation_binding')
  return reports[0]
 def stopped(self):
  if not self.control.exists(): return None
  action=json.loads(self.control.read_text(encoding='utf8')).get('action')
  return action if action in {'pause','cancel'} else None
 def snapshot_preflight(self):
  """Build and audit real, filtered inputs only; never starts Docker training."""
  result={"seasons_allowed":[2019,2020,2021,2022,2023],"phases":{}}
  for phase,algorithm,_ in PLAN:
   parquet,manifest=build_historical_snapshot(self.root,phase,algorithm,self.dir/'preflight_inputs'/phase)
   frame=pd.read_parquet(parquet); result["phases"][phase]={"rows":len(frame),"seasons":sorted(map(int,frame.season.unique())),"duplicates":int(frame.match_id.duplicated().sum()),"missing_by_feature":frame.isna().sum().to_dict(),"class_distribution":frame['resultado_1x2'].value_counts().to_dict(),"manifest":str(manifest)}
   if set(frame.season)&{2024,2025,2026} or frame.match_id.duplicated().any(): raise RuntimeError('invalid_real_snapshot')
  atomic_json(self.dir/'snapshot_preflight.json',result); return result
 def recover_interrupted_state(self):
  """Mark a stale active state failed only when no service lock exists."""
  if self.lock.exists(): raise RuntimeError('service_lock_present')
  if not self.state.exists(): return {"recovered":False,"reason":"no_state"}
  current=json.loads(self.state.read_text(encoding='utf8'))
  if current.get('state') not in {State.EXECUTOR_RUNNING,State.WAITING_DOWNLOADS}: return {"recovered":False,"reason":"state_not_active"}
  failure={"failed_at_utc":datetime.now(timezone.utc).isoformat(),"state":State.FAILED,"reason":"interrupted_before_exception_handling","previous":current}
  atomic_json(self.dir/'failure_report.json',failure); self.write(State.FAILED,reason=failure['reason'],failure_report=str(self.dir/'failure_report.json')); return {"recovered":True,"failure_report":str(self.dir/'failure_report.json')}
 def run(self):
  try: return self._run()
  except Exception as exc:
   self.dir.mkdir(parents=True,exist_ok=True)
   failure={"failed_at_utc":datetime.now(timezone.utc).isoformat(),"state":State.FAILED,"reason":type(exc).__name__,"detail":str(exc),"experiments":self.results}
   atomic_json(self.dir/'failure_report.json',failure); self.write(State.FAILED,reason=str(exc),failure_report=str(self.dir/'failure_report.json'))
   raise
 def _run(self):
  if subprocess.run(['git','branch','--show-current'],cwd=self.root,capture_output=True,text=True).stdout.strip()!='rick': raise RuntimeError('branch_not_rick')
  validation=self.validation(); started=time.monotonic(); self.write(State.WAITING_DOWNLOADS,validation=str(validation))
  with RunLock(self.lock):
   while not inspect_download_gate(self.root).get('ready'):
    if self.stopped()=='cancel': self.write(State.FAILED,reason='cancelled'); return
    if self.stopped()=='pause': self.write(State.PAUSED,reason='paused'); return
    if time.monotonic()-started>WAIT_SECONDS: self.write(State.FAILED,reason='download_wait_timeout'); return
    time.sleep(300)
   if shutil.disk_usage(self.root).free<MIN_FREE_BYTES: self.write(State.FAILED,reason='insufficient_storage'); return
   experiment=time.monotonic(); baseline=None; best=None
   for phase,algorithm,family in PLAN:
    if time.monotonic()-experiment>EXPERIMENT_SECONDS: break
    if self.stopped(): self.write(State.PAUSED if self.stopped()=='pause' else State.FAILED,reason=self.stopped()); return
    self.write(State.EXECUTOR_RUNNING,phase=phase)
    incoming=self.dir/'inputs'/phase; outgoing=self.dir/'outputs'/phase; outgoing.mkdir(parents=True,exist_ok=True)
    parquet,manifest=build_historical_snapshot(self.root,phase,algorithm,incoming)
    command=historical_command(incoming,outgoing,parquet.name,manifest.name)
    result=subprocess.run(command,capture_output=True,text=True,timeout=PHASE_SECONDS)
    if result.returncode: self.write(State.FAILED,reason='container_failure',phase=phase,stderr=result.stderr[-2000:]); return
    metric=json.loads((outgoing/'result.json').read_text(encoding='utf8'))
    c=Candidate(phase,algorithm,family,(2019,2020,2021),(2022,2023),metric['accuracy'],metric['f1_macro'],metric['accuracy_std'])
    baseline=baseline or c; decision=decide(c,baseline); row={**metric,'decision':decision}; self.results.append(row)
    if best is None or (decision in {Decision.KEEP,Decision.TARGET} and c.accuracy>best['accuracy']): best=row
    if decision==Decision.TARGET: self.finish(State.TARGET_REACHED,best); return
   self.finish(State.LIMIT_REACHED,best)
 def finish(self,state,best):
  self.dir.mkdir(parents=True,exist_ok=True); report={"finished_at_utc":datetime.now(timezone.utc).isoformat(),"state":state,"best_candidate":best,"experiments":self.results,"operational_models_modified":False,"reserved_seasons_used":False}
  atomic_json(self.dir/'final_report.json',report); (self.dir/'final_report.md').write_text(f"# O4-D final\n\nState: {state}\n\nExperiments: {len(self.results)}\n",encoding='utf8'); self.write(state,best_candidate=best,report_json=str(self.dir/'final_report.json'))
