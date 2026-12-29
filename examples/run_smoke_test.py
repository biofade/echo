#!/usr/bin/env python3
"""2-second clean-room verification for the ECHO v6.3 release.
Run from the repository root:  python examples/run_smoke_test.py
Asserts: frozen-core SHA-256, CLI exit 0, and bit-exact (<=1e-12) agreement of both example scores with examples/expected_outputs.json.
No network, no model weights, no data downloads, no PYTHONPATH required."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
EXPECT_CORE='fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6'
def sha(p):
    h=hashlib.sha256();
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def main():
    t0=time.time(); core=ROOT/'echo'/'echo63_core.py'
    h=sha(core); assert h==EXPECT_CORE, f'core SHA mismatch: {h}'
    exp=json.loads((ROOT/'examples'/'expected_outputs.json').read_text(encoding='utf-8'))
    assert exp['core_sha256']==EXPECT_CORE
    for name,e in exp['examples'].items():
        out=ROOT/'examples'/(name+'.smoke.json')
        cmd=[sys.executable,str(ROOT/'echo_score.py'),'--pdb',str(ROOT/'examples'/name),'--buffer',e['buffer'],'--json',str(out),'--quiet']
        env=os.environ.copy(); env.pop('PYTHONPATH',None)
        r=subprocess.run(cmd,cwd=str(ROOT),env=env,capture_output=True,text=True)
        assert r.returncode==0, f'{name} CLI failed: {r.stderr[-2000:]}'
        d=json.loads(out.read_text(encoding='utf-8')); out.unlink()
        assert d['core_sha256']==EXPECT_CORE
        for dom in ('whole','cdr'):
            for k,v in e[dom].items():
                got=float(d[dom][k]); diff=abs(got-float(v)); assert diff<=1e-12, f'{name} {dom} {k}: {got} vs {v} (diff {diff})'
                assert diff<=1e-12
        maxd=max(abs(float(d[dom][k])-float(e['reference'][dom][k])) for dom in ('whole','cdr') for k in e[dom])
        assert maxd<=1e-12, f'{name} reference mismatch {maxd}'
        print(f'PASS {name}: buffer={e["buffer"]} n_res={e["n_res"]} whole R_ECHO={float(e["whole"]["R_LSE_A"]):.10f} cdr R_ECHO={float(e["cdr"]["R_LSE_A"]):.10f} max|diff|={maxd:.2e}')
    print(f'SMOKE_TEST_PASS core_sha256={h} elapsed_s={time.time()-t0:.2f}')
    return 0
if __name__=='__main__': sys.exit(main())
