# Each "# %%" block = one Kaggle notebook cell. Accelerator: GPU T4 x2, Internet: On.

# %% 1. check GPU + find dataset
!nvidia-smi
!ls /kaggle/input/

# %% 2. clone private repo WITHOUT printing the token (secret name must match what you created in Kaggle Secrets)
import subprocess
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("TOKEN_GH")          # handout text says TOKEN_GH, its code says GH_TOKEN: use YOUR secret's name
repo = "github.com/<your-user>/<your-private-repo>.git"
r = subprocess.run(["git", "clone", f"https://{token}@{repo}", "/kaggle/working/project"], capture_output=True, text=True)
print("clone ok" if r.returncode == 0 else "clone failed")
subprocess.run(["git", "-C", "/kaggle/working/project", "remote", "set-url", "origin", f"https://{repo}"])
del token

# %% 3. install
%cd /kaggle/working/project
!pip install -q -r requirements.txt            # pin the vllm version that works on T4 and write it in requirements.txt
PACK = "/kaggle/input/<course-dataset>/course_pack_v1"   # adjust to what `ls` shows
!python tests/test_core.py

# %% 4. debug on 20 questions first (never submit --limit outputs)
!python src/run.py --system dense --split dev --pack {PACK} --limit 20 --out runs/debug/dense

# %% 5. self-check (optional, handout 6.2): oracle on 50 dev questions, expect EM >= ~25%
!python src/run.py --system oracle --split dev --pack {PACK} --limit 50 --out runs/selfcheck
!python {PACK}/../score.py runs/selfcheck/predictions.jsonl --pack {PACK} --split dev --partial   # adjust score.py path

# %% 6. full runs (use Save Version > Save & Run All for long runs)
for sys_, split in [("closed_book","dev"),("oracle","dev"),("dense","dev"),("closed_book","hidden"),("dense","hidden")]:
    !python src/run.py --system {sys_} --split {split} --pack {PACK}

# %% 7. my metrics vs score.py (put both tables in the report)
!python src/eval_mine.py runs/dev/dense/predictions.jsonl --pack {PACK}
!python score.py runs/dev/dense/predictions.jsonl --pack {PACK} --split dev
!python score.py runs/dev/dense/predictions.jsonl --pack {PACK} --split dev --compare runs/dev/closed_book/predictions.jsonl
!python score.py runs/hidden/dense/predictions.jsonl --pack {PACK} --split hidden --validate-only
!python score.py runs/hidden/closed_book/predictions.jsonl --pack {PACK} --split hidden --validate-only

# %% 8. zip outputs, then download; stop the session afterwards
!cd /kaggle/working && zip -r runs.zip project/runs
