# %% [markdown]
# # Phase 3 Execution Notebook: Knowledge Graph & GraphRAG
# Kaggle settings: **Accelerator: GPU T4 x2**, **Internet: On**, attach the course-pack dataset.
# For the full run use **Save Version -> Save & Run All (Commit)**.

# %% [code]
# 1. Check GPU and locate the course pack
!nvidia-smi
import glob
print("course pack candidates:", glob.glob("/kaggle/input/**/course_pack_v1", recursive=True))

# %% [code]
# 2. Clone the private repository without leaking the token
import subprocess, os, shutil
from kaggle_secrets import UserSecretsClient

repo = "github.com/Ali-Aghaee/rag-project.git"
try:
    token = UserSecretsClient().get_secret("TOKEN_GH")
    clone_url = f"https://{token}@{repo}"
except Exception as e:
    print("No TOKEN_GH secret found, trying public clone:", e)
    clone_url = f"https://{repo}"

dst = "/kaggle/working/rag-project"
if os.path.exists(dst):
    shutil.rmtree(dst)
r = subprocess.run(["git", "clone", clone_url, dst], capture_output=True, text=True)
print("Clone status:", "SUCCESS" if r.returncode == 0 else "FAILED")
if r.returncode != 0:
    print(r.stderr[-1200:])
subprocess.run(["git", "-C", dst, "remote", "set-url", "origin", f"https://{repo}"])
try:
    del token
except Exception:
    pass

# %% [code]
# 3. Enter repo, install dependencies, locate course pack
%cd /kaggle/working/rag-project
!pip install -q -r requirements.txt
import glob
cands = sorted(glob.glob("/kaggle/input/**/course_pack_v1", recursive=True))
print("PACK candidates:", cands)
PACK = cands[0] if cands else "/kaggle/input/datasets/aminheari/anlp-course-pack/course_pack_v1"
!ls {PACK}
!ls -lh silver_kg.jsonl phase2_hybrid_dev_predictions.jsonl

# %% [code]
# 4. CPU unit tests for Phase 3 mechanisms (no GPU needed)
!python tests/test_core_p3.py

# %% [code]
# 5. Quick debug extraction (3 passages) - optional smoke test, comment out to save time
!python src/extract_triples.py --pack {PACK} --config configs/kg.yaml --out runs/debug/extraction --limit 3
!head -n 5 runs/debug/extraction/kg_triples.jsonl

# %% [code]
# 6. Full extraction on the 200 kg_subset passages + evaluation
!python src/extract_triples.py --pack {PACK} --config configs/kg.yaml --out runs/extraction
!python src/evaluate_extraction.py --pack {PACK} \
    --triples runs/extraction/kg_triples.jsonl \
    --stats runs/extraction/extraction_stats.json \
    --silver-kg silver_kg.jsonl \
    --out runs/extraction/eval_report.json
!cat runs/extraction/eval_report.md

# %% [code]
# 7. GraphRAG on dev + paired comparison with Phase 2 Hybrid
!python src/run.py --system graph --split dev --pack {PACK} --config configs/kg.yaml
!python score.py runs/dev/graph/predictions.jsonl --pack {PACK} --split dev \
    --compare phase2_hybrid_dev_predictions.jsonl | tee runs/dev/graph/score.txt

# %% [code]
# 8. Optional ablation: 1-hop GraphRAG on dev (comment out to save GPU time)
!python src/run.py --system graph_k1 --split dev --pack {PACK} --config configs/kg.yaml
!python score.py runs/dev/graph_k1/predictions.jsonl --pack {PACK} --split dev \
    --compare phase2_hybrid_dev_predictions.jsonl | tee runs/dev/graph_k1/score.txt

# %% [code]
# 9. GraphRAG on hidden split + format validation (hidden labels are held by TAs)
!python src/run.py --system graph --split hidden --pack {PACK} --config configs/kg.yaml
!python score.py runs/hidden/graph/predictions.jsonl --pack {PACK} --split hidden --validate-only

# %% [code]
# 10. Zip every output for download from the notebook Output tab
!cd /kaggle/working/rag-project && zip -r /kaggle/working/P3_runs.zip runs/
!ls -lh /kaggle/working/P3_runs.zip
