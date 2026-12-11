from __future__ import annotations

from argparse import ArgumentParser, Namespace
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from dli.dynamic_learned_index import DynamicLearnedIndex

if TYPE_CHECKING:
    from dli.abstract_index import AbstractDynamicIndex


class DeleteFrom(Enum):
    NEWEST = 'newest'
    OLDEST = 'oldest'
    RANDOM = 'random'


class IndexType(Enum):
    PYTHON = 'python'
    RUST = 'rust'

    @property
    def dtype(self) -> Literal['f16', 'f32']:
        match self:
            case IndexType.PYTHON:
                return 'f32'
            case IndexType.RUST:
                return 'f16'
            case _:
                raise NotImplementedError


def map_index_type_to_class(index_type: IndexType) -> type[AbstractDynamicIndex]:
    match index_type:
        case IndexType.PYTHON:
            return DynamicLearnedIndex
        case IndexType.RUST:
            # Local import: the external py_dynamic_learned_index crate is needed only
            # when the Rust index is actually requested, so a plain (Python-only) run
            # never requires a Rust toolchain.
            from dli.rust_index_facade import RustIndex  # noqa: PLC0415

            return RustIndex
        case _:
            raise NotImplementedError


@dataclass
class CLIArguments:
    index_config_name: str
    scenario_config_name: str
    index_type: str
    dtype: Literal['f16', 'f32'] = 'f32'
    experiment_dir: Path | None = None

    def __init__(self, args: Namespace) -> None:
        self.index_config_name = args.index_config_name
        self.scenario_config_name = args.scenario_config_name
        self.env_config_name = args.env_config_name
        self.index_type = args.index_type
        self.dtype = args.dtype
        self.experiment_dir = args.experiment_dir


def parse_arguments() -> CLIArguments:
    """Process command line arguments."""
    parser = ArgumentParser()
    parser.add_argument(
        '--index_config_name',
        type=str,
        required=True,
        help=(
            'Name of the index configuration file, see experiments/configs/index. Do not include the .yml extension.'
        ),
    )
    parser.add_argument(
        '--scenario_config_name',
        type=str,
        required=True,
        help=(
            'Name of the scenario configuration file, see experiments/configs/experiment-scenario. '
            'Do not include the .yml extension.'
        ),
    )
    parser.add_argument(
        '--env_config_name',
        type=str,
        required=True,
        help=(
            'Name of the environment configuration file, see experiments/configs/environment. '
            'Do not include the .yml extension.'
        ),
        default='metacentrum',
    )
    parser.add_argument(
        '--index_type',
        type=IndexType,
        default=IndexType.PYTHON,
        help=('What dynamic learned index implementation should be used'),
    )
    parser.add_argument(
        '--dtype',
        type=str,
        choices=['f16', 'f32'],
        default='f32',
        help=('Data type for the dataset tensors'),
    )
    parser.add_argument(
        '--experiment_dir',
        type=Path,
        default=None,
        help=('Directory where the experiment results should be stored.'),
    )
    args = parser.parse_args()
    return CLIArguments(args)
