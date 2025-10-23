import argparse
import sys
from pathlib import Path
import subprocess
import textwrap

ROOT = Path(__file__).resolve().parents[1]  # Projektroot
WF = ROOT / "workflow_joint.yaml"
RAW = ROOT / "data" / "raw" / "daten.csv"

DUMMY_CSV = """\
patient_id,age_years,center,outcome_name,value,steroid_use,genotype
p1,5,CH-1,NSAA,20,1,del45-50
p1,6,CH-1,NSAA,22,1,del45-50
p2,7,CH-2,PUL,30,0,unknown
p2,8,CH-2,PUL,28,0,unknown
p3,10,CH-1,CK,1200,1,dup2
"""

def ensure_dummy_data():
    (ROOT / "data" / "raw").mkdir(parents=True, exist_ok=True)
    RAW.write_text(DUMMY_CSV, encoding="utf-8")
    print(f"[ok] Dummy-Rohdaten angelegt: {RAW}")

def run_workflow(workflow: Path):
    if not workflow.exists():
        sys.exit(f"[error] Workflow fehlt: {workflow}")
    cmd = f'python "{ROOT / "src" / "orchestrate.py"}" --workflow "{workflow}"'
    print(f"[run] {cmd}")
    rc = subprocess.call(cmd, shell=True, cwd=str(ROOT))
    if rc != 0:
        sys.exit(f"[error] Workflow exit code {rc}")
    print("[ok] Workflow erfolgreich.")

def main():
    ap = argparse.ArgumentParser(
        description="Projekt-Runner (startet Orchestrator oder legt Dummy-Daten an).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
            Beispiele:
              python src/app.py run
              python src/app.py run --workflow workflow_joint.yaml
              python src/app.py make-dummy
        """),
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Workflow starten")
    p_run.add_argument("--workflow", default=str(WF), help="Pfad zur workflow YAML")

    sub.add_parser("make-dummy", help="Dummy-Rohdaten in data/raw anlegen")

    args = ap.parse_args()

    if args.cmd == "make-dummy":
        ensure_dummy_data()
    elif args.cmd == "run":
        run_workflow(Path(args.workflow))

if __name__ == "__main__":
    main()

