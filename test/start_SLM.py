"""Explicit entry point for the clean SLM workflow; importing this module does not start calculations."""
import argparse
from pathlib import Path
import sys

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slm_optimization.config import load_preset
from slm_optimization.workflow import run_batch


def main(argv=None):
    """Load presets and a few overrides, then run the batch and print result paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preset', required=True, help='presets name or JSON file path')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--repeats', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--output', help='Parent directory for optimization results')
    parser.add_argument('--task-name', help='Name used in the results directory')
    parser.add_argument('--threads', type=int, help='Explicitly set the number of CPU processes')
    args = parser.parse_args(argv)
    overrides = {key: val for key, val in {'max_steps': args.steps, 'repeats': args.repeats,
                 'seed': args.seed, 'device': args.device}.items() if val is not None}
    config = load_preset(args.preset, overrides=overrides)
    if args.threads is not None:
        import torch
        torch.set_num_threads(args.threads)
    results = run_batch([config], output_root=args.output or config.output_root, repeats=config.repeats,
                        task_name=args.task_name)
    for result in results:
        print(result.run_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
