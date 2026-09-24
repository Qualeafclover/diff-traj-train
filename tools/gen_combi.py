import argparse
import itertools
import sys
from copy import deepcopy
from pathlib import Path
from pprint import pformat
from typing import cast

import yaml
from yaml.nodes import MappingNode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.get_root import get_project_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--infile", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=None)
    return parser.parse_args()


class Combination:
    def __init__(self, name: str, pairs: dict[str, object]):
        self.name = name
        self.pairs = pairs

    def __repr__(self) -> str:
        return f"Combination(name={self.name}, pairs={self.pairs})"


class Placeholder:
    def __init__(self):
        pass

    def __repr__(self) -> str:
        return "<placeholder>"


def get_combinations(combi_config: dict[str, object]):
    found_combis = []

    def find_recursive(
        partial_config: dict[str, object] | list[object],
    ) -> None:
        values = partial_config.values() if isinstance(partial_config, dict) else partial_config
        for value in values:
            if isinstance(value, Combination):
                found_combis.append(value)
                find_recursive(value.pairs)
            elif isinstance(value, (dict, list)):
                find_recursive(value)

    find_recursive(combi_config)
    name_key_combis = {(combi.name, tuple(combi.pairs.keys())) for combi in found_combis}
    assert len(name_key_combis) == len({name for name, _ in name_key_combis}), (
        f"Combination names must be unique across different key sets. Found: \n{pformat(name_key_combis)}"
    )
    return list(name_key_combis)


def set_combination(combi_config: dict[str, object], combi_dict: dict[str, str]):
    def set_recursive(partial_config: dict[str, object] | list[object]):
        if isinstance(partial_config, dict):
            for key, value in partial_config.items():
                if isinstance(value, Combination):
                    set_recursive(value.pairs)
                    selected_key = combi_dict[value.name]
                    partial_config[key] = value.pairs[selected_key]
                elif isinstance(value, (dict, list)):
                    set_recursive(value)
        elif isinstance(partial_config, list):
            for idx, value in enumerate(partial_config):
                if isinstance(value, Combination):
                    set_recursive(value.pairs)
                    selected_key = combi_dict[value.name]
                    partial_config[idx] = value.pairs[selected_key]
                elif isinstance(value, (dict, list)):
                    set_recursive(value)

    combi_config_copy = deepcopy(combi_config)
    set_recursive(combi_config_copy)
    return combi_config_copy


def purge_placeholder(combi_config: dict[str, object]):
    def purge_recursive(partial_config: dict[str, object] | list[object]):
        if isinstance(partial_config, dict):
            to_purge = []
            for key, value in partial_config.items():
                if isinstance(value, Placeholder):
                    to_purge.append(key)
                elif isinstance(value, (dict, list)):
                    purge_recursive(value)
            for key in to_purge:
                del partial_config[key]
        elif isinstance(partial_config, list):
            to_purge = []
            for idx, value in enumerate(partial_config):
                if isinstance(value, Placeholder):
                    to_purge.append(idx)
                elif isinstance(value, (dict, list)):
                    purge_recursive(value)
            for idx in reversed(to_purge):
                del partial_config[idx]
    purge_recursive(combi_config)
    return combi_config


def main():
    args = parse_args()
    project_root = get_project_root()
    if not args.infile.is_absolute():
        args.infile = project_root / args.infile
    args.infile = args.infile.resolve()

    if args.outdir is None:
        args.outdir = args.infile.parent / "configs"
    elif not args.outdir.is_absolute():
        args.outdir = project_root / args.outdir
    args.outdir = args.outdir.resolve()
    args.outdir.mkdir(parents=True, exist_ok=True)

    yaml.add_constructor(
        "!combination",
  lambda loader, node: Combination(
      **{
          str(k): v
          for k, v in loader.construct_mapping(
              cast(MappingNode, node)
          ).items()
      }
  ),
        Loader=yaml.SafeLoader,
    )

    yaml.add_constructor(
        "!placeholder",
        lambda loader, node: Placeholder(),
        Loader=yaml.SafeLoader,
    )

    combi_config = yaml.safe_load(args.infile.read_text())
    combinations = sorted(get_combinations(combi_config), key=lambda x: x[0])

    if not combinations:
        outpath = args.outdir / args.infile.name
        config = purge_placeholder(combi_config)
        yaml.safe_dump(config, outpath.open("w"), sort_keys=False)
        print(f"No combinations found. Wrote config to {outpath}")
        print(f"Generated 1 configuration in {args.outdir}")
        return

    combination_keys, combination_values = zip(*combinations)

    print(f"Found combinations: {combination_keys}")

    generated_count = 0
    for combi_value in itertools.product(*combination_values):
        combi_dict = dict(zip(combination_keys, combi_value))
        config = purge_placeholder(set_combination(combi_config, combi_dict))
        config_name = "-".join(f"{k}={v}" for k, v in zip(combination_keys, combi_value))
        outpath = args.outdir / f"{config_name}.yaml"
        yaml.safe_dump(config, outpath.open("w"), sort_keys=False)
        print(f"Wrote config to {outpath}")
        generated_count += 1
    print(f"Generated {generated_count} configurations in {args.outdir}")


if __name__ == "__main__":
    main()
