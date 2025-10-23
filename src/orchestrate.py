# src/orchestrate.py
import argparse, logging, subprocess, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("orchestrator")

@dataclass
class Step:
    name: str
    task: str
    params: Dict[str, Any] = field(default_factory=dict)
    depends_on: List[str] = field(default_factory=list)
    retries: int = 0
    retry_delay: float = 1.0

def load_workflow(path: Path) -> List[Step]:
    if not path.exists():
        raise FileNotFoundError(f"Workflow-Datei fehlt: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or "steps" not in data:
        raise ValueError("Workflow YAML braucht ein Top-Level 'steps'")
    steps = []
    seen = set()
    for s in data["steps"]:
        name = s.get("name")
        if not name or name in seen:
            raise ValueError(f"Schrittname fehlt/dupliziert: {name}")
        seen.add(name)
        steps.append(Step(
            name=name,
            task=s["task"],
            params=s.get("params", {}) or {},
            depends_on=s.get("depends_on", []) or [],
            retries=int(s.get("retries", 0) or 0),
            retry_delay=float(s.get("retry_delay", 1.0) or 1.0),
        ))
    return steps

def topo_sort(steps: List[Step]) -> List[Step]:
    by = {s.name: s for s in steps}
    indeg = {s.name: 0 for s in steps}
    for s in steps:
        for d in s.depends_on:
            if d not in by:
                raise ValueError(f"Unbekannte Abhängigkeit '{d}' in '{s.name}'")
            indeg[s.name] += 1
    q = [n for n,deg in indeg.items() if deg==0]
    out = []
    while q:
        n = q.pop(0); out.append(by[n])
        for s in steps:
            if n in s.depends_on:
                indeg[s.name] -= 1
                if indeg[s.name]==0: q.append(s.name)
    if len(out)!=len(steps):
        raise ValueError("Zyklische Abhängigkeiten erkannt.")
    return out

def run_shell(cmd: str, cwd: Path|None=None, check: bool=True) -> int:
    log.info(f"[shell] {cmd}")
    res = subprocess.run(cmd, shell=True, cwd=str(cwd) if cwd else None)
    if check and res.returncode != 0:
        raise RuntimeError(f"Exit {res.returncode}: {cmd}")
    return res.returncode

def run(steps: List[Step]):
    order = topo_sort(steps)
    done = set()
    for s in order:
        for dep in s.depends_on:
            if dep not in done:
                raise RuntimeError(f"Abhängigkeit '{dep}' nicht erledigt")
        attempt = 0
        while True:
            try:
                if s.task == "shell":
                    run_shell(**s.params)
                else:
                    raise ValueError(f"Unbekannter Task: {s.task}")
                log.info(f"<== {s.name} OK")
                done.add(s.name)
                break
            except Exception as e:
                attempt += 1
                if attempt > s.retries:
                    log.error(f"<XX {s.name} FAIL: {e}")
                    raise
                log.warning(f"!! {s.name} Fehler: {e} | retry in {s.retry_delay}s ({attempt}/{s.retries})")
                time.sleep(s.retry_delay)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workflow", "-w", type=Path, default=Path("workflow_joint.yaml"))
    args = ap.parse_args()
    steps = load_workflow(args.workflow)
    log.info(f"Starte Workflow {args.workflow} ({len(steps)} Steps)")
    run(steps)
    log.info("Fertig.")
if __name__ == "__main__":
    main()

