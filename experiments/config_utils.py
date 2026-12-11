from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from cli import DeleteFrom
from datasets import (
    SUPPORTED_CLUSTERING,
    SUPPORTED_DATASETS,
    DataDistribution,
    QueryDistribution,
)
from jsonschema import Draft202012Validator

from dli.compaction_strategy import SUPPORTED_COMPACTION_STRATEGIES
from dli.compaction_strategy.compaction_strategy import RebuildStrategy
from dli.config.dli import SUPPORTED_DELETION_METHODS
from dli.config.train_config import SUPPORTED_RETRAIN_STRATEGIES
from dli.faiss_facade import SUPPORTED_DISTANCE_FUNCTIONS
from dli.loss_functions import SUPPORTED_LOSS_FUNCTIONS
from dli.regressor import SUPPORTED_REGRESSORS
from dli.regressor_features import ALL_FEATURES as REGRESSOR_ALL_FEATURES
from dli.router import SUPPORTED_ROUTERS
from dli.search_strategy import SUPPORTED_SEARCH_STRATEGIES

""" Helper functions for loading and validating YAML configs for experiments. """

CONFIGS_DIR = Path(__file__).resolve().parent / 'configs'

_ENVIRONMENT_CONFIG_SCHEMA: dict[str, Any] = {
    '$schema': 'https://json-schema.org/draft/2020-12/schema',
    'type': 'object',
    'required': ['dataset_path_prefix', 'dataset_config'],
    'properties': {
        'dataset_path_prefix': {
            'type': 'string',
            'minLength': 1,
        },
        'dataset_config': {
            'type': 'string',
            'enum': list(SUPPORTED_DATASETS.keys()),
        },
        'n_clusters': {
            'type': 'integer',
            'enum': SUPPORTED_CLUSTERING,
        },
        'cluster_shuffle_ratio': {
            'type': 'number',
            'minimum': 0.0,
            'maximum': 1.0,
        },
        'data_distribution': {
            'type': 'string',
            'enum': [x.value for x in DataDistribution],
        },
        'queries': {'type': 'string', 'enum': [x.value for x in QueryDistribution]},
        'save_per_operation_data': {'type': 'boolean'},
        'n_queries': {
            'type': 'integer',
            'minimum': 1,
        },
    },
    'additionalProperties': False,
}

_INDEX_CONFIG_SCHEMA: dict[str, Any] = {
    '$schema': 'https://json-schema.org/draft/2020-12/schema',
    'type': 'object',
    'required': ['dli'],
    'properties': {
        'dli': {
            'type': 'object',
            'required': [
                'arity',
                'bucket_shape',
                'distance_function',
                'sample_threshold',
                'compaction_strategy',
                'deletion_method',
                'strategies',
            ],
            'properties': {
                'arity': {'type': 'integer', 'minimum': 1},
                'buffer_size': {'type': 'integer', 'minimum': 1},
                'bucket_shape': {
                    'type': 'array',
                    'items': {
                        'type': 'integer',
                        'minimum': 1,
                    },
                    'minItems': 2,
                    'maxItems': 2,
                },
                'distance_function': {
                    'type': 'string',
                    'enum': list(SUPPORTED_DISTANCE_FUNCTIONS.keys()),
                },
                'sample_threshold': {
                    'type': 'integer',
                    'minimum': 1000,
                },
                'compaction_strategy': {
                    'type': 'string',
                    'enum': list(SUPPORTED_COMPACTION_STRATEGIES.keys()),
                },
                'deletion_method': {
                    'type': 'string',
                    'enum': list(SUPPORTED_DELETION_METHODS.keys()),
                },
                'strategies': {
                    'type': 'array',
                    'items': {
                        'type': 'string',
                        'enum': list(SUPPORTED_SEARCH_STRATEGIES.keys()),
                    },
                    'minItems': 1,
                },
                'rebuild_strategy': {
                    'type': 'string',
                    'enum': [x.value for x in RebuildStrategy],
                },
                'train_config': {
                    'type': 'object',
                    'required': ['epochs', 'lr', 'balance_classes', 'retrain_strategy'],
                    'properties': {
                        'epochs': {
                            'type': 'integer',
                        },
                        'lr': {
                            'type': 'number',
                        },
                        'balance_classes': {
                            'type': 'boolean',
                        },
                        'retrain_strategy': {
                            'type': 'string',
                            'enum': list(SUPPORTED_RETRAIN_STRATEGIES.keys()),
                        },
                        'early_stopping': {
                            'type': 'object',
                            'required': ['patience', 'validation_split_ratio'],
                            'properties': {
                                'patience': {'type': 'integer', 'minimum': 0},
                                'validation_split_ratio': {
                                    'type': 'number',
                                    'minimum': 0.0,
                                    'maximum': 1.0,
                                },
                            },
                        },
                        'validation_split_ratio': {
                            'type': 'number',
                            'minimum': 0.0,
                            'maximum': 1.0,
                        },
                        'patience': {'type': 'integer', 'minimum': 0},
                    },
                },
                'router_type': {
                    'type': 'string',
                    'enum': list(SUPPORTED_ROUTERS.keys()),
                },
                'router_config': {
                    'type': 'object',
                    'required': [
                        'k',
                        'distance_function',
                        'regressor_type',
                        'regressor_config',
                        'query_reservoir_config',
                    ],
                    'properties': {
                        'k': {
                            'type': 'number',
                        },
                        'distance_function': {
                            'type': 'string',
                            'enum': list(SUPPORTED_DISTANCE_FUNCTIONS.keys()),
                        },
                        'regressor_type': {
                            'type': 'string',
                            'enum': list(SUPPORTED_REGRESSORS.keys()),
                        },
                        'regressor_config': {
                            'type': 'object',
                            'required': [
                                'arity',
                                'used_features',
                                'scale',
                                'hidden_layers',
                                'train_config',
                                'loss_fn',
                            ],
                            'properties': {
                                'arity': {
                                    'type': 'integer',
                                    'minimum': 1,
                                },
                                'used_features': {
                                    'type': 'array',
                                    'items': {
                                        'type': 'string',
                                        'enum': REGRESSOR_ALL_FEATURES,
                                    },
                                    'minItems': 1,
                                },
                                'scale': {
                                    'type': 'string',
                                    'enum': ['features', 'labels', 'both', 'none'],
                                },
                                'hidden_layers': {
                                    'type': 'array',
                                    'items': {
                                        'type': 'integer',
                                        'minimum': 1,
                                    },
                                    'minItems': 0,
                                },
                                'train_config': {
                                    'type': 'object',
                                    'required': [
                                        'epochs',
                                        'lr',
                                        'balance_classes',
                                        'retrain_strategy',
                                    ],
                                    'properties': {
                                        'epochs': {
                                            'type': 'integer',
                                        },
                                        'lr': {
                                            'type': 'number',
                                        },
                                        'balance_classes': {
                                            'type': 'boolean',
                                        },
                                        'retrain_strategy': {
                                            'type': 'string',
                                            'enum': list(SUPPORTED_RETRAIN_STRATEGIES.keys()),
                                        },
                                        'early_stopping': {
                                            'type': 'object',
                                            'required': [
                                                'patience',
                                                'validation_split_ratio',
                                            ],
                                            'properties': {
                                                'patience': {
                                                    'type': 'integer',
                                                    'minimum': 0,
                                                },
                                                'validation_split_ratio': {
                                                    'type': 'number',
                                                    'minimum': 0.0,
                                                    'maximum': 1.0,
                                                },
                                            },
                                        },
                                    },
                                },
                                'loss_fn': {
                                    'type': 'string',
                                    'enum': list(SUPPORTED_LOSS_FUNCTIONS.keys()),
                                },
                                'loss_fn_params': {
                                    'type': 'object',
                                    'properties': {
                                        'weighing_scheme': {
                                            'type': 'string',
                                            'enum': [
                                                'lambdaRank_scheme',
                                                'rankNet_scheme',
                                                'rankNetWeightedByGTDiff_scheme',
                                                'rankNetWeightedByGTDiffPowed_scheme',
                                                'ndcgLoss1_scheme',
                                                'ndcgLoss2_scheme',
                                                'ndcgLoss2PP_scheme',
                                            ],
                                        },
                                        'k': {
                                            'type': 'integer',
                                            'minimum': 1,
                                        },
                                        'sigma': {
                                            'type': 'number',
                                            'minimum': 0.0,
                                        },
                                        'mu': {
                                            'type': 'number',
                                            'minimum': 0.0,
                                        },
                                        'margin': {
                                            'type': 'number',
                                            'minimum': 0.0,
                                        },
                                        'temperature': {
                                            'type': 'number',
                                            'minimum': 0.0,
                                        },
                                        'powered_relevancies': {
                                            'type': 'boolean',
                                        },
                                        'stochastic': {
                                            'type': 'boolean',
                                        },
                                        'n_samples': {
                                            'type': 'integer',
                                            'minimum': 1,
                                        },
                                        'beta': {
                                            'type': 'number',
                                            'minimum': 0.0,
                                        },
                                        'log_scores': {
                                            'type': 'boolean',
                                        },
                                    },
                                },
                                'frozen': {
                                    'type': 'string',
                                    'enum': ['none', 'linear', 'mlp', 'all'],
                                },
                            },
                        },
                    },
                    'query_reservoir_config': {
                        'type': 'object',
                        'required': ['capacity', 'dim', 'init'],
                        'properties': {
                            'capacity': {
                                'type': 'integer',
                                'minimum': 1,
                            },
                            'dim': {
                                'type': 'integer',
                                'minimum': 1,
                            },
                            'init': {
                                'type': 'string',
                                'enum': ['random'],
                            },
                        },
                    },
                    'n_candidates': {
                        'type': 'integer',
                        'minimum': 1,
                    },
                    'scratch_percentage_cutoff': {
                        'type': 'number',
                        'minimum': 0.0,
                        'maximum': 1.0,
                    },
                    'minimum_training_percentage': {
                        'type': 'number',
                        'minimum': 0.0,
                        'maximum': 1.0,
                    },
                    'inserts_to_retrain': {
                        'type': 'integer',
                        'minimum': 1,
                    },
                    'deletes_to_retrain': {
                        'type': 'integer',
                        'minimum': 1,
                    },
                    'synchronous_training': {
                        'type': 'boolean',
                    },
                },
                'maintain_statistics': {
                    'type': 'boolean',
                },
                'always_search_buffer': {
                    'type': 'boolean',
                },
                'recalculate_centroid': {
                    'type': 'boolean',
                },
                'cache_k': {
                    'type': 'integer',
                    'minimum': 0,
                },
                'retrain_after_every_insert': {
                    'type': 'boolean',
                },
                'num_threads': {
                    'type': 'integer',
                    'minimum': 1,
                },
            },
            'additionalProperties': False,
        },
    },
    'additionalProperties': False,
}

_SCENARIO_CONFIG_SCHEMA: dict[str, Any] = {
    '$schema': 'https://json-schema.org/draft/2020-12/schema',
    'type': 'object',
    'required': [
        'search',
        'initial_batch_ratio',
        'delete_ratio',
        'delete_from',
        'batches',
    ],
    'anyOf': [{'required': ['batches']}, {'required': ['batch_sizes']}],
    'properties': {
        'search': {
            'type': 'object',
            'required': [
                'k',
                'n_candidates',
                'faiss_max_threads',
                'python_max_workers',
                'verbose',
            ],
            'properties': {
                'k': {
                    'type': 'integer',
                    'minimum': 1,
                },
                'n_candidates': {
                    'anyOf': [
                        {'type': 'integer', 'minimum': 1},
                        {
                            'type': 'array',
                            'items': {'type': 'integer', 'minimum': 1},
                            'minItems': 1,
                        },
                    ],
                },
                'faiss_max_threads': {
                    'type': 'integer',
                    'minimum': 0,
                },
                'python_max_workers': {
                    'type': 'integer',
                    'minimum': 0,
                },
                'verbose': {'type': 'boolean'},
                'ef_search': {
                    'type': 'integer',
                    'minimum': 1,
                },
                'alpha': {
                    'type': 'number',
                    'minimum': 0.0,
                    'maximum': 1.0,
                },
                'precompute_query_features': {'type': 'boolean'},
                'recall_target': {
                    'type': 'number',
                    'minimum': 0.0,
                    'maximum': 1.0,
                },
            },
            'additionalProperties': False,
        },
        'initial_batch_ratio': {
            'type': 'number',
            'minimum': 0,
            'maximum': 1.0,
        },
        'delete_ratio': {
            'type': 'number',
            'minimum': 0.0,
            'maximum': 1.0,
        },
        'batches': {
            'type': 'integer',
            'minimum': 0,
        },
        'delete_from': {
            'type': 'string',
            'enum': [x.value for x in DeleteFrom],
        },
        'batch_sizes': {
            'type': 'array',
            'items': {
                'type': 'integer',
                'minimum': 1,
            },
        },
    },
    'additionalProperties': False,
}

_EXTERNAL_INDEX_SCHEMA: dict[str, Any] = {
    '$schema': 'https://json-schema.org/draft/2020-12/schema',
    'type': 'object',
    'required': ['distance_function', 'strategies', 'bucket_shape'],
    'properties': {
        'distance_function': {
            'type': 'string',
            'enum': list(SUPPORTED_DISTANCE_FUNCTIONS.keys()),
        },
        'strategies': {
            'type': 'array',
            'items': {
                'type': 'string',
                'enum': list(SUPPORTED_SEARCH_STRATEGIES.keys()),
            },
            'minItems': 1,
        },
        'bucket_shape': {
            'type': 'array',
            'items': {
                'type': 'integer',
                'minimum': 1,
            },
            'minItems': 2,
            'maxItems': 2,
        },
    },
    'additionalProperties': True,
}


class ConfigType:
    def __init__(self, subfolder_name: str, validation_schema: dict):
        self.subfolder_name = subfolder_name
        self.validation_schema = validation_schema


_INDEX_CONFIG = ConfigType(
    subfolder_name='index',
    validation_schema=_INDEX_CONFIG_SCHEMA,
)

_LMI_CONFIG = ConfigType(
    subfolder_name='external-index',
    validation_schema=_INDEX_CONFIG_SCHEMA,  # LMI config has the same schema as index config
)

_EXPERIMENT_CONFIG = ConfigType(
    subfolder_name='experiment-scenario',
    validation_schema=_SCENARIO_CONFIG_SCHEMA,
)

_ENVIRONMENT_CONFIG = ConfigType(
    subfolder_name='environment',
    validation_schema=_ENVIRONMENT_CONFIG_SCHEMA,
)

_EXTERNAL_INDEX_CONFIG = ConfigType(subfolder_name='external-index', validation_schema=_EXTERNAL_INDEX_SCHEMA)


def _validate_yml_with_schema(schema: dict[str, Any], yml: dict[str, Any]) -> None:
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(yml), key=lambda e: (list(e.path), e.message))

    if errors:
        lines: list[str] = []
        for e in errors:
            path = '/'.join(str(p) for p in e.path) or '(root)'
            lines.append(f'{path}: {e.message}')
        raise ValueError('Invalid YAML config:\n - ' + '\n - '.join(lines))


def _load_yml(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f'Invalid YAML format in {path}: expected a mapping, got {type(data).__name__}')
    return data


def load_and_validate_config_data(config_type: ConfigType, filename: str) -> dict[str, Any]:
    """Load config data based on the given config type.

    Load the config stored in the `experiments/configs/{config_type.subfolder_name}/{filename}.yml`
    into a dictionary and validate it against the schema defined by the config type.

    Args:
        config_type (ConfigType): _type of the config to load
        filename (str): name of the specific config file (without .yml extension)

    Returns:
        dict[str, Any]: _description_

    """
    config_path = CONFIGS_DIR / config_type.subfolder_name / (filename + '.yml')
    config_yml = _load_yml(config_path)
    _validate_yml_with_schema(config_type.validation_schema, config_yml)
    config_yml['filename'] = filename

    if (
        config_type == _ENVIRONMENT_CONFIG
        and config_yml.get('queries', QueryDistribution.DEFAULT.value) == QueryDistribution.OOD.value
        and config_yml.get('data_distribution', DataDistribution.UNIFORM.value) == DataDistribution.UNIFORM.value
    ):
        msg = 'Invalid environment config: queries cannot be OOD when data distribution is UNIFORM'
        raise ValueError(msg)
    return config_yml
