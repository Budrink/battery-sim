"""Additional user-directed peak/cooling objective; original strict reports retained."""
import json,sys
from pathlib import Path
R=Path(__file__).resolve().parent
for name in sys.argv[1:]:
 d=json.loads((R/name/'first-two-report.json').read_text()); a,b=d['measured']['B10'],d['measured']['B17']; checks={}
 def bound(k,v,target,tolerance):
  checks[k]=dict(value=v,target=target,tolerance=tolerance,passes=v is not None and abs(v-target)<=tolerance)
 p1,p2=a['peaks'][0],b['peaks'][1]; response=a['peaks'][1]
 bound('first_peak_C',p1['temperature_C'] if p1 else None,1000,150)
 bound('second_peak_C',p2['temperature_C'] if p2 else None,950,100)
 bound('first_drop10_K',p1['drop10_K'] if p1 else None,279.529,100)
 bound('B10_at1790_C',a['at1790_C'],671.489,50)
 bound('B10_second_response_C',response['temperature_C'] if response else None,850,100)
 passed=bool(d['passes'] if 'passes' in d else all(v['passes'] for v in d['checks'].values())) and all(v['passes'] for v in checks.values())
 out=dict(scope='User resumed search: warmer sharp peaks, later B17, steeper B10 initial cooling. Unshifted physical time; existing first-two criteria still mandatory.',checks=checks,original_checks_pass=all(v['passes'] for v in d['checks'].values()),passes=passed)
 (R/name/'shape-search-report.json').write_text(json.dumps(out,indent=2)+'\n')
 print(name,json.dumps(out))
