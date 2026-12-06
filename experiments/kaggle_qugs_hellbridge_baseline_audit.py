# Paste the entire cell into Kaggle. It resumes from the existing benchmark's scores.
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import zipfile

import pandas as pd
from IPython.display import FileLink, Image, display

INPUT = Path('/kaggle/input')
WORK = Path('/kaggle/working')
PREVIOUS_OUTPUT = None  # Set a Kaggle folder or ZIP path if auto-discovery is ambiguous.
QUGS_A = Path('/kaggle/input/datasets/giangtuanhung/quatar-a/Dataset A')
HELL_H5 = Path('/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5')
QUGS_B = None  # Set only when the previous benchmark used A development -> B test.
CHECK_SIGNAL_ENERGY = True
RERUN_OBSERVED_SCORE = False  # True refits four reconstructors (PCA once), with the original seeds/epochs/batch.

RUN_NAME = 'qugs_hb_A_time_blocks_3seed_e50_p10_b48_clmm1scan1'
URL = 'https://github.com/TuanHungGiang/time-series-project.git'
AUDIT_COMMIT = 'cd7d868c2a98155dac055a31b4f3993b135d5443'
SOURCE_COMMIT = '09d81a4466668aa995d76446ae14c1d8e0c216bd'


def checkout(commit):
    folder = WORK / f'tsp_audit_{commit[:12]}'
    if not (folder / '.git').is_dir():
        subprocess.run(['git', 'init', '--quiet', str(folder)], check=True)
    git = ['git', '-C', str(folder)]
    probe = subprocess.run([*git, 'cat-file', '-e', f'{commit}^{{commit}}'], capture_output=True)
    if probe.returncode:
        subprocess.run([*git, 'fetch', '--no-tags', '--depth', '1', URL, commit], check=True)
    subprocess.run([*git, 'switch', '--quiet', '--detach', commit], check=True)
    head = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip()
    if head != commit:
        raise RuntimeError(f'Unexpected Git commit {head}')
    print('Git:', head, flush=True)
    return folder


def benchmark_path():
    if PREVIOUS_OUTPUT is not None:
        return Path(PREVIOUS_OUTPUT)
    expected = WORK / RUN_NAME
    if (expected / 'impact_all_policies.csv').is_file():
        return expected
    if expected.with_suffix('.zip').is_file():
        return expected.with_suffix('.zip')
    unpacked = [path.parent for path in INPUT.rglob('impact_all_policies.csv')]
    archives = list(INPUT.rglob('qugs_hb_*.zip'))
    candidates = [*unpacked, *archives]
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(f'Gắn ZIP kết quả của lượt QUGS–HellBridge trước và đặt PREVIOUS_OUTPUT nếu cần. Tìm thấy: {candidates}')


def unpack_output(path):
    if path.is_dir():
        return path
    if not path.is_file() or not zipfile.is_zipfile(path):
        raise FileNotFoundError(f'Không tìm thấy thư mục hoặc ZIP kết quả hợp lệ: {path}')
    identifier = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:12]
    target = WORK / f'baseline_audit_input_{identifier}'
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        markers = [PurePosixPath(n) for n in names if PurePosixPath(n).name == 'impact_all_policies.csv']
        if len(markers) != 1:
            raise ValueError('ZIP cần chứa đúng một lượt benchmark đã hoàn tất.')
        root = markers[0].parent
        # Read only files the audit uses, rather than extracting images and unrelated files.
        for item in archive.infolist():
            original = PurePosixPath(item.filename)
            if item.is_dir() or not original.is_relative_to(root):
                continue
            relative = original.relative_to(root)
            if relative.is_absolute() or '..' in relative.parts or any('\\' in p for p in relative.parts):
                raise ValueError('Invalid archive path')
            if relative.name not in {'protocol.json', 'impact_all_policies.csv', 'scores.csv.gz', 'epoch_losses_all.csv',
                                     'sensor_masks.csv', 'window_manifest.csv'}:
                continue
            output = target.joinpath(*relative.parts)
            output.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as src, output.open('wb') as dst:
                shutil.copyfileobj(src, dst)
    return target


if not INPUT.is_dir():
    raise RuntimeError('Cell này chạy trên Kaggle.')
WORK.mkdir(parents=True, exist_ok=True)
previous = unpack_output(benchmark_path())
if not (previous / 'impact_all_policies.csv').is_file():
    raise FileNotFoundError('Cần thư mục kết quả đầy đủ có impact_all_policies.csv và các tệp scores.csv.gz.')
if CHECK_SIGNAL_ENERGY or RERUN_OBSERVED_SCORE:
    if not QUGS_A.is_dir() or not HELL_H5.is_file():
        raise FileNotFoundError(f'Kiểm tra đường dẫn dữ liệu. QUGS={QUGS_A}, HellBridge={HELL_H5}')

run_id = hashlib.sha256(str(previous.resolve()).encode()).hexdigest()[:10]
out = WORK / f'baseline_fair_audit_{run_id}_observed{int(RERUN_OBSERVED_SCORE)}'
runner = checkout(AUDIT_COMMIT)
args = [sys.executable, '-u', '-m', 'clmm_timesnet.qugs_hellbridge_baseline_audit',
        '--previous', str(previous), '--out', str(out)]
if CHECK_SIGNAL_ENERGY or RERUN_OBSERVED_SCORE:
    args += ['--qugs-a', str(QUGS_A), '--hell-h5', str(HELL_H5)]
    if QUGS_B is not None:
        args += ['--qugs-b', str(QUGS_B)]
if RERUN_OBSERVED_SCORE:
    baseline_dir = checkout(SOURCE_COMMIT) / 'research/mdr_shm_kaggle'
    args += ['--rescore-observed', '--baseline-dir', str(baseline_dir)]
env = dict(os.environ, PYTHONPATH=str(runner / 'src'), PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
subprocess.run(args, cwd=WORK, env=env, check=True)

table = pd.read_csv(out / 'audit_mean_sd.csv')
columns = ['dataset', 'condition', 'method', 'seeds', 'native_auc_mean', 'two_tail_auc_mean',
           'native_recall_low_fpr_mean', 'two_tail_recall_low_fpr_mean', 'native_fpr_mean', 'two_tail_fpr_mean',
           'zero_reconstruction_auc_mean', 'energy_spearman_healthy_mean', 'energy_spearman_damage_mean']
print('AUC gốc và AUC hai đuôi. Recall thấp FPR được đọc từ ROC test.')
display(table.loc[table.condition.isin(['clean','sensor_0.50']), [c for c in columns if c in table]].round(4))
control = out / 'training_vs_zero_predictor.csv'
if control.is_file():
    print('Validation MSE đối chiếu dự báo 0 trên cùng cửa sổ healthy tham chiếu')
    display(pd.read_csv(control).dropna(subset=['validation_gain_vs_zero']).round(5))
for picture in sorted(out.glob('*_score_orientation.png')):
    display(Image(filename=str(picture), width=1000))
archive = Path(shutil.make_archive(str(out), 'zip', root_dir=out))
display(FileLink(str(archive.relative_to(WORK))))
