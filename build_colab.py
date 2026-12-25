"""Writes colab.ipynb: the whole study (localisation, marker sweep, RL training, navigation and crowd
experiments, figures) with every source file embedded, results kept on Google Drive.

Run it after changing the code: python build_colab.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = sorted([*HERE.glob("ddnav/*.py"), *HERE.glob("tests/*.py"), HERE / "run.py"])


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


files = {str(p.relative_to(HERE)).replace("\\", "/"): p.read_text(encoding="utf-8") for p in SOURCES}

cells = [
    md("# diffdrive-ekf-navigation\n\n"
       "Warehouse robot study: EKF localisation over 20 warehouses, marker density and reflections, "
       "three RL policy seeds (PPO, 3M steps each), then pure pursuit, DWA and RL on 60 unseen warehouses "
       "with and without people walking the aisles.\n\n"
       "**Runtime > Run all.** Everything is written to Google Drive. If the runtime disconnects, Run all "
       "again: finished experiments are skipped and RL training resumes from its last checkpoint.\n\n"
       "It all runs on the CPU, so a GPU does not help. On the free 2 core runtime expect about 4 to 5 hours."),
    code("!nproc\n!free -g | head -2"),
    code("from google.colab import drive\n"
         "drive.mount('/content/drive')\n"
         "ROOT = '/content/drive/MyDrive/diffdrive-ekf-navigation-results'\n"
         "import os; os.makedirs(ROOT, exist_ok=True); print(ROOT)\n"
         "WORKERS = os.cpu_count()"),
    code("# the source code of the project, written into the VM\n"
         "import os\n"
         f"FILES = {json.dumps(files, indent=0)}\n"
         "for path, text in FILES.items():\n"
         "    p = os.path.join('/content/ddnav', path)\n"
         "    os.makedirs(os.path.dirname(p), exist_ok=True)\n"
         "    open(p, 'w').write(text)\n"
         "%cd /content/ddnav\n"
         "print(len(FILES), 'files written')"),
    code("!pip install -q \"gymnasium>=1.0\" \"stable-baselines3>=2.3\"\n"
         "!python -m pytest -q -p no:cacheprovider tests"),
    code("# localisation and marker experiments (about 20 minutes)\n"
         "!python -u run.py localisation --out \"$ROOT\" --maps 20 --workers $WORKERS\n"
         "!python -u run.py landmarks --out \"$ROOT\" --maps 20 --workers $WORKERS"),
    code("# The long cell: three policy seeds. Run it again after a disconnect and it carries on.\n"
         "!python -u run.py train --out \"$ROOT\" --seeds 0 1 2"),
    code("# navigation in 60 unseen warehouses, then the crowd sweep\n"
         "!python -u run.py navigation --out \"$ROOT\" --maps 60 --workers $WORKERS\n"
         "!python -u run.py crowd --out \"$ROOT\" --maps 60 --workers $WORKERS"),
    code("!python -u run.py plots --out \"$ROOT\"\n"
         "!python -u run.py animate --out \"$ROOT\"\n"
         "!python -u run.py summary --out \"$ROOT\" > /dev/null"),
    code("# paste this output back into the chat\n"
         "print(open(f'{ROOT}/summary.md').read())"),
    code("from IPython.display import Image, display\n"
         "for f in ['tour_map.png', 'localisation_error.png', 'calibration.png', 'landmarks.png',\n"
         "          'rl_training.png', 'navigation_0people.png', 'navigation_8people.png', 'crowd.png']:\n"
         "    p = f'{ROOT}/{f}'\n"
         "    if os.path.exists(p):\n"
         "        display(Image(p))"),
    code("# results, figures and the three policies, without training checkpoints\n"
         "!cd \"$ROOT\" && rm -f results.zip && zip -q -r results.zip . -x \"*/checkpoint*.zip\" -x results.zip\n"
         "!ls -lh \"$ROOT/results.zip\"\n"
         "from google.colab import files\n"
         "files.download(f'{ROOT}/results.zip')"),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                                    "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
(HERE / "colab.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"colab.ipynb written with {len(files)} embedded files")
