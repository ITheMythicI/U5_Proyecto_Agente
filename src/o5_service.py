"""Prepared-but-disabled O5 autonomous service and integrity preflight."""
from __future__ import annotations
import hashlib,json,shutil,time
from datetime import datetime,timezone
from pathlib import Path
from src.orchestration.orchestrator import RunLock,atomic_json
ROOT=Path(__file__).resolve().parents[1]; BASE=ROOT/'data'/'experimental'/'o5'; LIMITS={'configurations':500,'initial':45,'optimization':225,'advanced':230,'seconds':18000,'cpus':6,'memory_gb':8,'min_free_bytes':12*1024**3}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class O5Service:
 def __init__(self,root=ROOT): self.root=Path(root);self.dir=self.root/'data'/'experimental'/'o5'/'runs';self.state=self.dir/'state.json';self.lock=self.dir/'service.lock'
 def preflight(self):
  report=json.loads((self.root/'data'/'experimental'/'o5'/'families_report.json').read_text(encoding='utf8')); results={}
  for key,meta in report['families'].items():
   p=self.root/'data'/'experimental'/'o5'/'families'/f'{key}.parquet';m=self.root/'data'/'experimental'/'o5'/'families'/f'{key}.manifest.json';results[key]={'parquet_hash_ok':sha(p)==meta['sha256'],'manifest_hash':sha(m),'rows':meta['rows'],'seasons':meta['seasons']}
  if not all(x['parquet_hash_ok'] and x['rows']==1900 and x['seasons']==[2019,2020,2021,2022,2023] for x in results.values()):raise RuntimeError('family_integrity_failure')
  if shutil.disk_usage(self.root).free<LIMITS['min_free_bytes']:raise RuntimeError('insufficient_storage')
  value={'prepared_at_utc':datetime.now(timezone.utc).isoformat(),'limits':LIMITS,'families':results,'enabled':False};self.dir.mkdir(parents=True,exist_ok=True);atomic_json(self.dir/'preflight.json',value);return value
 def initialize(self):
  self.preflight()
  with RunLock(self.lock): atomic_json(self.state,{'state':'PREPARED_NOT_STARTED','enabled':False,'created_at_utc':datetime.now(timezone.utc).isoformat(),'limits':LIMITS,'completed_configurations':0,'effective_fits':0})
