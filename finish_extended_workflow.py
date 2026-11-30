"""Local continuation: wait for authorized training, evaluate fusion, build paper draft."""
import json, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
STATE=ROOT/'outputs/extended_workflow_status.json'
def save(stage,**kwargs):STATE.write_text(json.dumps(dict(stage=stage,**kwargs),indent=2),encoding='utf-8')
def run(args,log):
    with (ROOT/'outputs'/log).open('w',encoding='utf-8') as f:
        subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
def main():
    try:
        save('waiting_for_training')
        deadline=time.time()+7200
        while time.time()<deadline:
            p=ROOT/'outputs/yolo_extended_v1/status.json'
            if p.exists():
                s=json.loads(p.read_text())
                if s['status']=='failed':raise RuntimeError(s.get('error'))
                if s['status']=='complete':break
            time.sleep(30)
        else:raise TimeoutError('Training did not finish within two hours')
        save('evaluating_fusion')
        run([sys.executable,'-u','evaluate_fusion.py'],'fusion_evaluation_v1.log')
        save('building_paper')
        runtime=Path('C:/Users/mitra/.cache/codex-runtimes/codex-primary-runtime/dependencies')
        skill=Path('C:/Users/mitra/.codex/plugins/cache/openai-primary-runtime/documents/26.1011.11113/skills/documents')
        run([str(runtime/'node/bin/node.exe'),str(skill/'container_tools/mark_artifact_operation_started.mjs'),'--operation-kind','edit','--expected-output-count','1','--output-format','docx'],'extended_paper_marker.log')
        run([str(runtime/'python/python.exe'),'-X','utf8','update_paper_extended.py'],'extended_paper_build.log')
        save('paper_draft_ready_visual_review_pending',paper='outputs/paper_extended_revision_v1/Mitra_NITCon2027_Extended_Experiments.docx')
    except Exception as exc:
        save('failed',error=repr(exc));raise
if __name__=='__main__':main()
