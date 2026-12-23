"""Run the pinned official MODS evaluator without training or parameter selection."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluator', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--method', default='AIRS-SAM3')
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    repo = a.evaluator.resolve()
    revision = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != 'b243918cb142d76dee72141a562db94d6aa7649c':
        raise ValueError('MODS evaluator revision mismatch')
    if subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain'], text=True).strip():
        raise ValueError('MODS evaluator working tree is modified')
    import yaml
    cfg = yaml.safe_load(a.config.read_text())
    if cfg.get('SEGMENTATIONS', {}).get('INPUT_COLORS') != [[247, 195, 37], [41, 167, 224], [90, 75, 164]]:
        raise ValueError('Configure RGB colors in obstacle, water, sky order')
    subprocess.run([sys.executable, str(repo / 'modb_evaluation.py'), a.method, '--config-file', str(a.config.resolve()), '--sequences', '0', '--workers', str(a.workers)], cwd=repo, check=True)


if __name__ == '__main__':
    main()
