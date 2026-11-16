# %% [markdown]
# # Phase 2 Execution Notebook: Hybrid RAG & Attributed QA
# Run on Kaggle with Accelerator: GPU T4 x2, Internet: On.

# %% [code]
# 1. Check GPU environment and identify dataset
!nvidia-smi
!ls /kaggle/input/

# %% [code]
# 2. Clone private GitHub repository securely without leaking the token
import subprocess
from kaggle_secrets import UserSecretsClient

token = UserSecretsClient().get_secret("TOKEN_GH")
repo = "github.com/Ali-Aghaee/rag-project.git"

r = subprocess.run(
    ["git", "clone", f"https://{token}@{repo}", "/kaggle/working/project2"],
    capture_output=True, text=True
)
print("Clone status:", "SUCCESS" if r.returncode == 0 else "FAILED")
subprocess.run(["git", "-C", "/kaggle/working/project2", "remote", "set-url", "origin", f"https://{repo}"])
del token

# %% [code]
# 3. Navigate and install dependencies
%cd /kaggle/working/project2
!pip install -q -r requirements.txt

# Adjust PACK to match Kaggle input dataset path
PACK = "/kaggle/input/datasets/aminheari/anlp-course-pack/course_pack_v1"
!ls {PACK}

# %% [code]
# 4. Run unit tests
!python tests/test_core_p2.py

# %% [code]
# 5. Debug run on 10 questions first (never submit debug outputs)
!python src/run.py --system hybrid --split dev --pack {PACK} --limit 10 --out runs/debug/hybrid

# %% [code]
# 6. Full Phase 2 Production Runs
# (Use 'Save Version' -> 'Save & Run All (Commit)' for long unattended execution)

# Run 1: Main Hybrid RAG on dev
!python src/run.py --system hybrid --split dev --pack {PACK}

# Run 2: Granularity experiment (sentence-level BM25 with max-pooling) on dev
!python src/run.py --system granularity --split dev --pack {PACK}

# Run 3: Gold-masked abstention evaluation on dev
!python src/run.py --system gold_masked --split dev --pack {PACK}

# Run 4: Final Hybrid RAG on hidden split
!python src/run.py --system hybrid --split hidden --pack {PACK}

# %% [code]
# 7. Scoring and Evaluation with score.py
# (Copy score.py from course pack or starter kit)
!python score.py runs/dev/hybrid/predictions.jsonl --pack {PACK} --split dev

# Paired difference against Phase 1 dense baseline (if Phase 1 run is available)
# !python score.py runs/dev/hybrid/predictions.jsonl --pack {PACK} --split dev --compare /path/to/phase1/runs/dev/dense/predictions.jsonl

# Score granularity experiment
!python score.py runs/dev/granularity/predictions.jsonl --pack {PACK} --split dev

# Score gold-masked abstention experiment
!python score.py runs/dev/gold_masked/predictions.jsonl --pack {PACK} --split dev

# Structural format validation for hidden predictions
!python score.py runs/hidden/hybrid/predictions.jsonl --pack {PACK} --split hidden --validate-only

# %% [code]
# 8. Create final delivery archive P2_404723297.zip
!cd /kaggle/working/project2 && zip -r /kaggle/working/P2_404723297.zip runs/
print("P2_404723297.zip ready for download in /kaggle/working/")
