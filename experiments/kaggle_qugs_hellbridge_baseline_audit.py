# Paste the entire cell into Kaggle. It reuses saved scores or rebuilds them if missing.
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
REBUILD_IF_MISSING = True  # Rebuild the original three-seed benchmark in a fresh session.
RERUN_OBSERVED_SCORE = False  # True refits four reconstructors (PCA once), with the original seeds/epochs/batch.

QUGS_MODE = 'A_to_B' if QUGS_B else 'A_time_blocks'
RUN_NAME = f'qugs_hb_{QUGS_MODE}_3seed_e50_p10_b48_clmm1scan1'
URL = 'https://github.com/TuanHungGiang/time-series-project.git'
AUDIT_COMMIT = 'cd7d868c2a98155dac055a31b4f3993b135d5443'
BENCHMARK_COMMIT = 'e4f2422e2ac03918a8248d703e9074d091701e20'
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
    roots = (INPUT, WORK)
    unpacked = {path.parent for root in roots for path in root.rglob('impact_all_policies.csv')
                if not any(part.startswith('baseline_audit_input_') for part in path.parts)}
    exact = {path for path in unpacked if path.name == RUN_NAME}
    if len(exact) == 1:
        return exact.pop()
    if len(unpacked) == 1:
        return unpacked.pop()
    if unpacked:
        raise ValueError(f'Tìm thấy nhiều thư mục benchmark. Đặt PREVIOUS_OUTPUT. {sorted(unpacked)}')

    archives = {path for root in roots for path in root.rglob('*.zip') if is_benchmark_zip(path)}
    exact = {path for path in archives if path.stem == RUN_NAME}
    if len(exact) == 1:
        return exact.pop()
    if len(archives) == 1:
        return archives.pop()
    if archives:
        raise ValueError(f'Tìm thấy nhiều ZIP benchmark. Đặt PREVIOUS_OUTPUT. {sorted(archives)}')
    return None


def is_benchmark_zip(path):
    try:
        with zipfile.ZipFile(path) as archive:
            names = [PurePosixPath(name).name for name in archive.namelist()]
            return 'impact_all_policies.csv' in names and 'scores.csv.gz' in names
    except (OSError, zipfile.BadZipFile):
        return False


def unpack_output(path):
    if path.is_dir():
        return path
    if not path.is_file() or not zipfile.is_zipfile(path):
        raise FileNotFoundError(f'Không tìm thấy thư mục hoặc ZIP kết quả hợp lệ: {path}')
    file_info = path.stat()
    fingerprint = f'{path.resolve()}|{file_info.st_size}|{file_info.st_mtime_ns}'
    identifier = hashlib.sha256(fingerprint.encode()).hexdigest()[:12]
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


def runner_env(repo):
    return dict(os.environ, PYTHONPATH=str(repo / 'src'), PYTHONIOENCODING='utf-8',
                OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')


def ensure_gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Bật GPU trong Kaggle Settings để train. Nếu có ZIP cũ, gắn ZIP để audit trên CPU.')


def rebuild_benchmark(out):
    ensure_gpu()
    benchmark = checkout(BENCHMARK_COMMIT)
    source = checkout(SOURCE_COMMIT) / 'research/mdr_shm_kaggle'
    probe = subprocess.run([sys.executable, '-c', 'from torch_geometric.nn import GATConv'], capture_output=True)
    if probe.returncode:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--retries', '1', '--timeout', '20',
                        'torch-geometric==2.7.0'], check=True)
        subprocess.run([sys.executable, '-c', 'from torch_geometric.nn import GATConv'], check=True)
    if not (source / 'run_hellbridge_source_baselines.py').is_file():
        raise FileNotFoundError(f'Thiếu mã nguồn baseline trong {source}')
    command = [sys.executable, '-u', '-m', 'clmm_timesnet.qugs_hellbridge_benchmark',
               '--qugs-a', str(QUGS_A), '--hell-h5', str(HELL_H5), '--out', str(out),
               '--baseline-dir', str(source), '--epochs', '50', '--patience', '10', '--batch-size', '48',
               '--seeds', '20270905', '20270913', '20270929', '--local-scan', '--models',
               'pca_spe', 'timesnet_native', 'tranad', 'moderntcn', 'scatterad', 'cnn_ae_1d', 'relative_energy']
    if QUGS_B is not None:
        command += ['--qugs-b', str(QUGS_B)]
    print('Không tìm thấy điểm đã lưu. Bắt đầu benchmark 3 seed, tối đa 50 epoch, patience 10, batch 48.', flush=True)
    subprocess.run(command, cwd=WORK, env=runner_env(benchmark), check=True)
    if not (out / 'impact_all_policies.csv').is_file():
        raise RuntimeError(f'Benchmark chưa tạo đủ kết quả trong {out}')
    archive = Path(shutil.make_archive(str(out), 'zip', root_dir=out))
    print('ZIP benchmark dùng lại cho các session sau', flush=True)
    display(FileLink(str(archive.relative_to(WORK))))
    return out


if not INPUT.is_dir():
    raise RuntimeError('Cell này chạy trên Kaggle.')
WORK.mkdir(parents=True, exist_ok=True)
source_path = benchmark_path()
if source_path is None and not REBUILD_IF_MISSING:
    raise FileNotFoundError('Gắn ZIP benchmark hoặc bật REBUILD_IF_MISSING để tạo lại điểm.')
if CHECK_SIGNAL_ENERGY or RERUN_OBSERVED_SCORE or source_path is None:
    if not QUGS_A.is_dir() or not HELL_H5.is_file():
        raise FileNotFoundError(f'Kiểm tra đường dẫn dữ liệu. QUGS={QUGS_A}, HellBridge={HELL_H5}')
    if QUGS_B is not None and not Path(QUGS_B).is_dir():
        raise FileNotFoundError(QUGS_B)

if source_path is None:
    previous = rebuild_benchmark(WORK / RUN_NAME)
else:
    previous = unpack_output(source_path)
    print(f'Dùng lại điểm benchmark từ {source_path}', flush=True)
if not (previous / 'impact_all_policies.csv').is_file():
    raise FileNotFoundError('Cần thư mục kết quả đầy đủ có impact_all_policies.csv và các tệp scores.csv.gz.')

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
    ensure_gpu()
    baseline_dir = checkout(SOURCE_COMMIT) / 'research/mdr_shm_kaggle'
    args += ['--rescore-observed', '--baseline-dir', str(baseline_dir)]
subprocess.run(args, cwd=WORK, env=runner_env(runner), check=True)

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
