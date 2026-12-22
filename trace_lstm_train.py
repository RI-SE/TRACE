"""Train the original single/pair LSTM-VAE against the currently loaded OpenLABEL file.
Run as a subprocess to avoid freezing the TRACE GUI.
"""
import argparse
import copy
import os
from pathlib import Path
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', choices=('single', 'pair'), required=True)
    ap.add_argument('--openlabel', required=True)
    ap.add_argument('--epochs', type=int, default=20)
    args = ap.parse_args()
    src = Path(args.openlabel).resolve()
    if not src.is_file() or src.suffix.lower() != '.json':
        ap.error('OpenLABEL JSON does not exist')
    if not 1 <= args.epochs <= 500:
        ap.error('epochs must be 1..500')
    root = Path(__file__).resolve().parent
    os.chdir(root)
    with (root / 'model' / f'config_{args.kind}.yaml').open() as f:
        cfg = copy.deepcopy(yaml.safe_load(f))
    cfg['data']['paths'] = [str(src)]
    cfg['data']['paths_library_json'] = str(root / 'cleaned' / (src.stem + '_paths_library.json'))
    cfg['train']['epochs'] = args.epochs
    cfg['train']['num_workers'] = 0  # in-memory dataset; avoid Windows spawn overhead
    (root / 'cleaned').mkdir(exist_ok=True)
    (root / 'models').mkdir(exist_ok=True)
    # The original dataset constructors create missing median/path libraries.
    # Build once before training so failures are reported as preparation errors.
    from training.paths_library import build_global_paths_library_cached
    if not Path(cfg['data']['paths_library_json']).exists():
        print('Generating missing median/path library...', flush=True)
        paths = build_global_paths_library_cached([str(src)], out_json=cfg['data']['paths_library_json'])
        if not paths:
            raise RuntimeError('No valid median paths could be extracted from this OpenLABEL file')
        print(f'Generated {len(paths)} paths', flush=True)
    if args.kind == 'single':
        from training.train_single import train
    else:
        from training.train_pair import train
    train(cfg)


if __name__ == '__main__':
    main()
