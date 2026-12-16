from abc import abstractmethod
import importlib
import os
import time
import json
import math
import copy
import threading
from functools import partial
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np

from torchvision import utils
from torch.utils.tensorboard import SummaryWriter

from .utils import *
from ..utils.general_utils import *
from ..utils.data_utils import recursive_to_device, cycle, ResumableSampler, InfSampler, DistributedInfSampler
from ..utils.dist_utils import *
from ..utils import grad_clip_utils, elastic_utils
from ..models.mixed_precision import PrecisionConvertibleModel


class BasicTrainer:
    """
    Trainer for basic training loop.
    
    Args:
        models (dict[str, nn.Module]): Models to train.
        dataset (torch.utils.data.Dataset): Training dataset.
        val_dataset (torch.utils.data.Dataset, optional): Validation dataset. Defaults to None.
        output_dir (str): Output directory.
        load_dir (str): Load directory.
        step (int): Step to load.
        batch_size (int): Batch size.
        batch_size_per_gpu (int): Batch size per GPU. If specified, batch_size will be ignored.
        val_batch_size_per_gpu (int, optional): Validation batch size per GPU. Defaults to batch_size_per_gpu.
        gradient_accumulation_steps (int): Number of full dataloader batches per optimizer step (gradient accumulation).
        max_steps (int, optional): Max optimizer steps. Must specify exactly one of max_steps/max_epochs.
        max_epochs (int, optional): Max epochs. Must specify exactly one of max_steps/max_epochs.
        epoch_length (int, optional): Number of optimizer steps per epoch. If None, auto-inferred from
            dataset size and effective batch size (`batch_size * gradient_accumulation_steps`) when possible.
        optimizer (dict): Optimizer config.
        lr_scheduler (dict): Learning rate scheduler config.
        lr_scheduler_step_on (str): LR scheduler update frequency, either 'step' or 'epoch'.
            Prefer 'step'. Scheduler args ending in `_epochs` (for example
            `T_max_epochs`, `total_iters_epochs`, `milestones_epochs`) are converted
            to optimizer-step counts using `epoch_length`.
        elastic (dict): Elastic memory management config.
        grad_clip (float or dict): Gradient clip config.
        ema_rate (float, list, or None): Exponential moving average rates. None to disable EMA.
        mix_precision_mode (str):
            - None: No mixed precision.
            - 'inflat_all': Hold a inflated fp32 master param for all params.
            - 'amp': Automatic mixed precision.
        mix_precision_dtype (str): Mixed precision dtype.
        fp16_scale_growth (float): Scale growth for FP16 gradient backpropagation.
        parallel_mode (str): Parallel mode. Options are 'ddp'.
        finetune_ckpt (dict): Finetune checkpoint.
        log_param_stats (bool): Log parameter stats.
        i_print (int): Print interval.
        i_log (int): Log interval.
        i_sample (int): Sample/snapshot interval.
        i_eval (int, optional): Evaluation interval. Defaults to i_sample.
        i_save (int): Save interval.
        i_ddpcheck (int): DDP check interval.
    """
    def __init__(self,
        models,
        dataset,
        *,
        val_dataset=None,
        output_dir,
        load_dir,
        step,
        max_steps=None,
        max_epochs=None,
        batch_size=None,
        batch_size_per_gpu=None,
        val_batch_size_per_gpu=None,
        gradient_accumulation_steps=1,
        epoch_length=None,
        optimizer={},
        lr_scheduler=None,
        lr_scheduler_step_on='step',
        elastic=None,
        grad_clip=None,
        ema_rate=None,
        fp16_mode=None,
        mix_precision_mode='inflat_all',
        mix_precision_dtype='float16',
        allow_tf32=False,
        float32_matmul_precision=None,
        fp16_scale_growth=1e-3,
        parallel_mode='ddp',
        finetune_ckpt=None,
        log_param_stats=False,
        log_grad_norm=False,
        prefetch_data=True,
        snapshot_batch_size=4,
        i_print=1000,
        i_log=500,
        i_sample=10000,
        i_eval=None,
        i_save=10000,
        i_ddpcheck=10000,
        dataloader_num_workers=-1,
        ddp_find_unused_parameters=False,
        resume_missing_key_prefixes=None,
        reset_optimizer_state_on_resume=False,
        log_detail='core',
        log_history_mode='steps',
        verbose=False,
        quiet=False,
        **kwargs
    ):
        assert batch_size is not None or batch_size_per_gpu is not None, 'Either batch_size or batch_size_per_gpu must be specified.'

        if 'batch_split' in kwargs:
            raise ValueError(
                'Unsupported option `batch_split` (removed). Use `gradient_accumulation_steps` instead: '
                'each optimizer step now runs `gradient_accumulation_steps` full dataloader batches with '
                'standard gradient accumulation (loss scaled by 1 / gradient_accumulation_steps). '
                'This is not equivalent to the old behavior, which split a single batch into micro-batches; '
                'update batch size and step counts accordingly.'
            )

        self.models = models
        self.dataset = dataset
        self.val_dataset = val_dataset
        self.gradient_accumulation_steps = int(gradient_accumulation_steps)
        self.max_steps = max_steps
        self.max_epochs = max_epochs
        self.epoch_length = epoch_length
        self.optimizer_config = optimizer
        self.lr_scheduler_config = lr_scheduler
        self.lr_scheduler_step_on = lr_scheduler_step_on
        self.elastic_controller_config = elastic
        self.grad_clip = grad_clip
        if ema_rate is not None:
            self.ema_rate = [ema_rate] if isinstance(ema_rate, float) else ema_rate
        else:
            self.ema_rate = None
        if fp16_mode is not None:
            mix_precision_dtype = 'float16'
            mix_precision_mode = fp16_mode
        self.allow_tf32 = bool(allow_tf32)
        self.float32_matmul_precision = float32_matmul_precision
        if self.allow_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            precision = "high" if self.float32_matmul_precision is None else str(self.float32_matmul_precision)
            torch.set_float32_matmul_precision(precision)
        self.mix_precision_mode = mix_precision_mode
        self.mix_precision_dtype = str_to_dtype(mix_precision_dtype)
        self.fp16_scale_growth = fp16_scale_growth
        self.parallel_mode = parallel_mode
        self.ddp_find_unused_parameters = bool(ddp_find_unused_parameters)
        if resume_missing_key_prefixes is None:
            resume_missing_key_prefixes = {}
        if not isinstance(resume_missing_key_prefixes, dict):
            raise TypeError('resume_missing_key_prefixes must be a dict keyed by model name.')
        self.resume_missing_key_prefixes = {}
        for model_name, prefixes in resume_missing_key_prefixes.items():
            if not isinstance(prefixes, (list, tuple)) or not all(
                isinstance(prefix, str) and prefix for prefix in prefixes
            ):
                raise TypeError(
                    'resume_missing_key_prefixes values must be non-empty string lists; '
                    f'got {model_name!r}: {prefixes!r}.'
                )
            self.resume_missing_key_prefixes[str(model_name)] = tuple(prefixes)
        self.reset_optimizer_state_on_resume = bool(reset_optimizer_state_on_resume)
        self.log_param_stats = log_param_stats
        self.log_grad_norm = bool(log_grad_norm)
        self.log_detail = str(log_detail)
        if self.log_detail not in ('core', 'timing', 'debug'):
            raise ValueError("log_detail must be one of 'core', 'timing', or 'debug'.")
        self.log_history_mode = str(log_history_mode)
        if self.log_history_mode not in ('steps', 'summary', 'none'):
            raise ValueError("log_history_mode must be one of 'steps', 'summary', or 'none'.")
        self.verbose = bool(verbose)
        self.quiet = bool(quiet)
        if self.verbose and self.quiet:
            raise ValueError("verbose and quiet cannot both be True.")
        self.prefetch_data = prefetch_data
        self.snapshot_batch_size = snapshot_batch_size
        self.log = []
        if self.prefetch_data:
            self._data_prefetched = None

        self.output_dir = output_dir
        self.i_print = i_print
        self.i_log = i_log
        self.i_sample = i_sample
        self.i_eval = i_eval if i_eval is not None else i_sample
        self.i_save = i_save
        self.i_ddpcheck = i_ddpcheck        

        if dist.is_initialized():
            # Multi-GPU params
            self.world_size = dist.get_world_size()
            self.rank = dist.get_rank()
            self.local_rank = dist.get_rank() % torch.cuda.device_count()
            self.is_master = self.rank == 0
        else:
            # Single-GPU params
            self.world_size = 1
            self.rank = 0
            self.local_rank = 0
            self.is_master = True

        self.batch_size = batch_size if batch_size_per_gpu is None else batch_size_per_gpu * self.world_size
        self.batch_size_per_gpu = batch_size_per_gpu if batch_size_per_gpu is not None else batch_size // self.world_size
        self.val_batch_size_per_gpu = val_batch_size_per_gpu if val_batch_size_per_gpu is not None else self.batch_size_per_gpu
        assert self.batch_size % self.world_size == 0, 'Batch size must be divisible by the number of GPUs.'
        assert self.gradient_accumulation_steps >= 1, 'gradient_accumulation_steps must be >= 1.'
        if self.epoch_length is None:
            self.epoch_length = self._infer_epoch_length()

        if (self.max_steps is None) == (self.max_epochs is None):
            raise ValueError("Specify exactly one of max_steps or max_epochs.")
        if self.max_steps is not None:
            self.max_steps = int(self.max_steps)
            if self.max_steps <= 0:
                raise ValueError("max_steps must be a positive integer.")
        else:
            self.max_epochs = int(self.max_epochs)
            if self.max_epochs <= 0:
                raise ValueError("max_epochs must be a positive integer.")
            if self.epoch_length is None:
                raise ValueError(
                    "max_epochs requires epoch_length. "
                    "Please set epoch_length explicitly or use a dataset with __len__ for auto inference."
                )
            self.max_steps = self.max_epochs * self.epoch_length

        if self.lr_scheduler_step_on not in ('step', 'epoch'):
            raise ValueError("lr_scheduler_step_on must be either 'step' or 'epoch'.")
        if self.lr_scheduler_config is not None and self.lr_scheduler_step_on == 'epoch' and self.epoch_length is None:
            raise ValueError(
                "lr_scheduler_step_on='epoch' requires epoch_length. "
                "Please set epoch_length explicitly or use a dataset with __len__ for auto inference."
            )

        self.init_models_and_more(**kwargs)
        self.prepare_dataloader(dataloader_num_workers)
        if self.val_dataset is not None:
            self.prepare_val_dataloader(**kwargs)
        
        # Load checkpoint
        self.step = 0
        if load_dir is not None and step is not None:
            self.load(load_dir, step)
        elif finetune_ckpt is not None:
            self.finetune_from(finetune_ckpt)
        
        if self.is_master:
            os.makedirs(os.path.join(self.output_dir, 'ckpts'), exist_ok=True)
            os.makedirs(os.path.join(self.output_dir, 'samples'), exist_ok=True)
            self.writer = SummaryWriter(os.path.join(self.output_dir, 'tb_logs'))

        if self.parallel_mode == 'ddp' and self.world_size > 1:
            self.check_ddp()
            
        if self.is_master:
            if self.verbose:
                print('\n\nTrainer initialized.')
                print(self)
            elif not self.quiet:
                print('\n\nTrainer initialized.')
                print(
                    f'  - Dataset: {self.dataset.__class__.__name__} '
                    f'({len(self.dataset) if hasattr(self.dataset, "__len__") else "unknown"} samples)'
                )
                if self.val_dataset is not None:
                    print(
                        f'  - Val dataset: {self.val_dataset.__class__.__name__} '
                        f'({len(self.val_dataset) if hasattr(self.val_dataset, "__len__") else "unknown"} samples)'
                    )
                print(f'  - Steps: {self.max_steps}')
                print(f'  - Batch size per GPU: {self.batch_size_per_gpu}')
                print(f'  - Log detail: {self.log_detail}')

    def __str__(self):
        lines = []
        lines.append(self.__class__.__name__)
        lines.append(f'  - Models:')
        for name, model in self.models.items():
            lines.append(f'    - {name}: {model.__class__.__name__}')
        lines.append(f'  - Dataset: {indent(str(self.dataset), 2)}')
        if self.val_dataset is not None:
            lines.append(f'  - Val dataset: {indent(str(self.val_dataset), 2)}')
        lines.append(f'  - Dataloader:')
        lines.append(f'    - Sampler: {self.dataloader.sampler.__class__.__name__}')
        lines.append(f'    - Num workers: {self.dataloader.num_workers}')
        lines.append(f'  - Number of steps: {self.max_steps}')
        if self.max_epochs is not None:
            lines.append(f'  - Number of epochs: {self.max_epochs}')
        if self.epoch_length is not None:
            lines.append(f'  - Epoch length: {self.epoch_length} steps')
        lines.append(f'  - Number of GPUs: {self.world_size}')
        lines.append(f'  - Batch size: {self.batch_size}')
        lines.append(f'  - Batch size per GPU: {self.batch_size_per_gpu}')
        lines.append(f'  - Gradient accumulation steps: {self.gradient_accumulation_steps}')
        lines.append(f'  - Optimizer: {self.optimizer.__class__.__name__}')
        lines.append(f'  - Learning rate: {self.optimizer.param_groups[0]["lr"]}')
        if self.lr_scheduler_config is not None:
            lines.append(f'  - LR scheduler: {self.lr_scheduler.__class__.__name__}')
            lines.append(f'    - Scheduler step on: {self.lr_scheduler_step_on}')
        if self.elastic_controller_config is not None:
            lines.append(f'  - Elastic memory: {indent(str(self.elastic_controller), 2)}')
        if self.grad_clip is not None:
            lines.append(f'  - Gradient clip: {indent(str(self.grad_clip), 2)}')
        lines.append(f'  - EMA rate: {self.ema_rate}')
        lines.append(f'  - Mixed precision dtype: {self.mix_precision_dtype}')
        lines.append(f'  - Mixed precision mode: {self.mix_precision_mode}')
        lines.append(f'  - Allow TF32: {self.allow_tf32}')
        if self.mix_precision_mode == 'amp' and self.mix_precision_dtype == torch.float16:
            lines.append(f'  - FP16 scale growth: {self.fp16_scale_growth}')
        lines.append(f'  - Parallel mode: {self.parallel_mode}')
        if self.parallel_mode == 'ddp':
            lines.append(f'  - DDP find unused parameters: {self.ddp_find_unused_parameters}')
        return '\n'.join(lines)

    @property
    def epoch(self):
        """Current epoch (0-based). Returns None if epoch_length is not set."""
        if self.epoch_length is None:
            return None
        return self.step // self.epoch_length

    @property
    def epoch_step(self):
        """Step within current epoch. Returns None if epoch_length is not set."""
        if self.epoch_length is None:
            return None
        return self.step % self.epoch_length

    @property
    def device(self):
        for _, model in self.models.items():
            if hasattr(model, 'device'):
                return model.device
        return next(list(self.models.values())[0].parameters()).device

    @staticmethod
    def _total_grad_norm(parameters):
        norms = []
        for parameter in parameters:
            grad = parameter.grad
            if grad is None:
                continue
            if grad.is_sparse:
                grad = grad.coalesce().values()
            norms.append(torch.linalg.vector_norm(grad.detach()).float())
        if not norms:
            return torch.tensor(0.0)
        return torch.linalg.vector_norm(torch.stack(norms))

    def _sync_timing(self):
        device = torch.device(self.device)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def _aggregate_timing_status(self, status):
        if not dist.is_initialized():
            return
        keys = [
            'time_zero_grad',
            'time_load_data',
            'time_training_losses',
            'time_backward',
            'time_optimizer',
            'time_log_item',
            'time_ema',
        ]
        vals = torch.tensor(
            [float(status.get(k, 0.0)) for k in keys],
            device=self.device,
            dtype=torch.float64,
        )
        vals_max = vals.clone()
        vals_sum = vals.clone()
        dist.all_reduce(vals_max, op=dist.ReduceOp.MAX)
        dist.all_reduce(vals_sum, op=dist.ReduceOp.SUM)
        vals_mean = vals_sum / float(self.world_size)
        for i, key in enumerate(keys):
            status[f'{key}_rank_max'] = vals_max[i].item()
            status[f'{key}_rank_mean'] = vals_mean[i].item()

    def _status_keys_for_log_detail(self):
        core_keys = {
            'acc',
            'top5_acc',
            'lr',
            'grad_norm',
            'avg_tokens',
        }
        timing_keys = core_keys | {
            'time_load_data',
            'time_training_losses',
            'time_backward',
            'time_optimizer',
            'time_optimizer_muon',
            'time_optimizer_adamw',
            'dense_preprocess_s',
            'sparse_build_s',
            'sparse_forward_s',
        }
        if self.log_detail == 'core':
            return core_keys
        if self.log_detail == 'timing':
            return timing_keys
        return None

    def _filter_log_for_detail(self, log):
        if self.log_detail == 'debug':
            return log

        filtered = {}
        if 'time' in log:
            filtered['time'] = {
                k: v for k, v in log['time'].items()
                if k in {'step', 'elapsed'}
            }
        if 'loss' in log:
            filtered['loss'] = log['loss']

        status_keys = self._status_keys_for_log_detail()
        if 'status' in log and status_keys is not None:
            status = {k: v for k, v in log['status'].items() if k in status_keys}
            if status:
                filtered['status'] = status

        if self.log_detail == 'timing':
            for key in ('scale', 'log_scale'):
                if key in log:
                    filtered[key] = log[key]

        if self.log_param_stats:
            for key in ('param_norms', 'param_grads'):
                if key in log:
                    filtered[key] = log[key]

        return filtered

    def _has_nonfinite_grad(self, params):
        for p in params:
            if p.grad is None:
                continue
            if not p.grad.isfinite().all():
                return True
        return False

    def _memory_profile_stage(self, stage):
        return None

    def _infer_epoch_length(self):
        if not hasattr(self.dataset, '__len__'):
            return None
        try:
            dataset_size = len(self.dataset)
        except TypeError:
            return None
        if dataset_size <= 0:
            return None
        effective_batch_size = self.batch_size * self.gradient_accumulation_steps
        return max(1, int(math.ceil(dataset_size / effective_batch_size)))
            
    def init_models_and_more(self, **kwargs):
        """
        Initialize models and more.
        """
        # Model-owned precision layout (must happen before DDP wrapping and before
        # collecting model_params/master_params).
        self._apply_and_check_training_precision()

        if self.world_size > 1:
            # Prepare distributed data parallel
            self.training_models = {
                name: DDP(
                    model,
                    device_ids=[self.local_rank],
                    output_device=self.local_rank,
                    bucket_cap_mb=128,
                    gradient_as_bucket_view=True,
                    find_unused_parameters=self.ddp_find_unused_parameters
                )
                for name, model in self.models.items()
            }
        else:
            self.training_models = self.models

        # Build master params
        self.model_params = sum(
            [[p for p in model.parameters() if p.requires_grad] for model in self.models.values()]
        , [])
        if self.mix_precision_mode == 'amp':
            self.master_params = self.model_params
            if self.mix_precision_dtype == torch.float16:
                self.scaler = torch.GradScaler()
        elif self.mix_precision_mode == 'inflat_all':
            self.master_params = make_master_params(self.model_params)
            if self.mix_precision_dtype == torch.float16:
                self.log_scale = 20.0
        elif self.mix_precision_mode is None:
            self.master_params = self.model_params
        else:
            raise NotImplementedError(f'Mix precision mode {self.mix_precision_mode} is not implemented.')

        # Build EMA params
        if self.ema_rate is not None and self.is_master:
            self.ema_params = [copy.deepcopy(self.master_params) for _ in self.ema_rate]

        # Initialize optimizer
        self.optimizer = self._build_optimizer()
        self._write_optimizer_param_groups()
        
        # Initalize learning rate scheduler
        if self.lr_scheduler_config is not None:
            self.lr_scheduler = self._build_lr_scheduler_from_config(self.lr_scheduler_config)

        # Initialize elastic memory controller
        if self.elastic_controller_config is not None:
            assert any([isinstance(model, (elastic_utils.ElasticModule, elastic_utils.ElasticModuleMixin)) for model in self.models.values()]), \
                'No elastic module found in models, please inherit from ElasticModule or ElasticModuleMixin'
            self.elastic_controller = getattr(elastic_utils, self.elastic_controller_config['name'])(**self.elastic_controller_config['args'])
            for model in self.models.values():
                if isinstance(model, (elastic_utils.ElasticModule, elastic_utils.ElasticModuleMixin)):
                    model.register_memory_controller(self.elastic_controller)

        # Initialize gradient clipper
        if self.grad_clip is not None:
            if isinstance(self.grad_clip, (float, int)):
                self.grad_clip = float(self.grad_clip)
            else:
                self.grad_clip = getattr(grad_clip_utils, self.grad_clip['name'])(**self.grad_clip['args'])

    def _resolve_lr_scheduler_ctor(self, name):
        if hasattr(torch.optim.lr_scheduler, name):
            return getattr(torch.optim.lr_scheduler, name)
        if "." in name:
            module_path, _, attr_name = name.rpartition(".")
            module = importlib.import_module(module_path)
            return getattr(module, attr_name)
        return globals()[name]

    def _epochs_to_scheduler_steps(self, value, config_path):
        if self.epoch_length is None:
            raise ValueError(
                f"{config_path} uses epoch-based scheduler units, but epoch_length is unknown. "
                "Set epoch_length explicitly or use max_epochs with a sized dataset."
            )
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{config_path} must be a number of epochs, got {value!r}.")
        if value <= 0:
            raise ValueError(f"{config_path} must be positive, got {value}.")
        return max(1, int(math.ceil(float(value) * self.epoch_length)))

    def _convert_epoch_scheduler_args(self, args, config_path):
        epoch_arg_map = {
            'total_iters_epochs': 'total_iters',
            'T_max_epochs': 'T_max',
            'step_size_epochs': 'step_size',
            'warmup_steps_epochs': 'warmup_steps',
        }
        for epoch_key, step_key in epoch_arg_map.items():
            if epoch_key not in args:
                continue
            if step_key in args:
                raise ValueError(
                    f"{config_path}.args cannot define both {step_key!r} and {epoch_key!r}."
                )
            args[step_key] = self._epochs_to_scheduler_steps(
                args.pop(epoch_key),
                f"{config_path}.args.{epoch_key}",
            )

        if 'milestones_epochs' in args:
            if 'milestones' in args:
                raise ValueError(
                    f"{config_path}.args cannot define both 'milestones' and 'milestones_epochs'."
                )
            milestones_epochs = args.pop('milestones_epochs')
            if not isinstance(milestones_epochs, (list, tuple)):
                raise TypeError(
                    f"{config_path}.args.milestones_epochs must be a list of epoch values."
                )
            args['milestones'] = [
                self._epochs_to_scheduler_steps(v, f"{config_path}.args.milestones_epochs[{i}]")
                for i, v in enumerate(milestones_epochs)
            ]
        return args

    def _build_lr_scheduler_from_config(self, cfg, config_path='lr_scheduler'):
        if not isinstance(cfg, dict):
            raise TypeError(f"{config_path} must be a dict, got {type(cfg).__name__}.")
        name = cfg.get('name', None)
        if not isinstance(name, str) or len(name) == 0:
            raise ValueError(f"{config_path}.name must be a non-empty string.")
        args = copy.deepcopy(cfg.get('args', {}))
        if not isinstance(args, dict):
            raise TypeError(f"{config_path}.args must be a dict, got {type(args).__name__}.")
        args = self._convert_epoch_scheduler_args(args, config_path)
        scheduler_ctor = self._resolve_lr_scheduler_ctor(name)
        if name in {'ChainedScheduler', 'SequentialLR'}:
            scheduler_cfgs = args.pop('schedulers', None)
            if not isinstance(scheduler_cfgs, list) or len(scheduler_cfgs) == 0:
                raise ValueError(f"{config_path}.args.schedulers must be a non-empty list for {name}.")
            schedulers = []
            for i, scheduler_cfg in enumerate(scheduler_cfgs):
                if not isinstance(scheduler_cfg, dict):
                    raise TypeError(
                        f"{config_path}.args.schedulers[{i}] must be a dict with keys 'name' and optional 'args'."
                    )
                if 'name' not in scheduler_cfg:
                    raise ValueError(f"{config_path}.args.schedulers[{i}].name is required.")
                if 'args' in scheduler_cfg and not isinstance(scheduler_cfg['args'], dict):
                    raise TypeError(f"{config_path}.args.schedulers[{i}].args must be a dict when provided.")
                schedulers.append(
                    self._build_lr_scheduler_from_config(
                        scheduler_cfg,
                        config_path=f"{config_path}.args.schedulers[{i}]",
                    )
                )
            if name == 'SequentialLR':
                return scheduler_ctor(self.optimizer, schedulers=schedulers, **args)
            return scheduler_ctor(schedulers=schedulers, **args)
        return scheduler_ctor(self.optimizer, **args)

    def _should_step_lr_scheduler(self, next_step):
        if self.lr_scheduler_config is None:
            return False
        if self.lr_scheduler_step_on == 'step':
            return True
        return next_step % self.epoch_length == 0

    def _resolve_optimizer_ctor(self, name):
        if hasattr(torch.optim, name):
            return getattr(torch.optim, name)
        if "." in name:
            module_path, _, attr_name = name.rpartition(".")
            module = importlib.import_module(module_path)
            return getattr(module, attr_name)
        return globals()[name]

    def _parse_optimizer_config(self, cfg, config_path='optimizer'):
        if not isinstance(cfg, dict):
            raise TypeError(f"{config_path} must be a dict, got {type(cfg).__name__}.")
        name = cfg.get('name', None)
        if not isinstance(name, str) or len(name) == 0:
            raise ValueError(f"{config_path}.name must be a non-empty string.")
        args = copy.deepcopy(cfg.get('args', {}))
        if not isinstance(args, dict):
            raise TypeError(f"{config_path}.args must be a dict, got {type(args).__name__}.")

        paramwise = cfg.get('paramwise', None)
        legacy_paramwise_cfg = cfg.get('paramwise_cfg', None)
        if paramwise is not None and legacy_paramwise_cfg is not None:
            raise ValueError(
                f"{config_path}.paramwise and {config_path}.paramwise_cfg cannot be provided together."
            )

        if paramwise is None and legacy_paramwise_cfg is not None:
            if not isinstance(legacy_paramwise_cfg, dict):
                raise TypeError(
                    f"{config_path}.paramwise_cfg must be a dict, got {type(legacy_paramwise_cfg).__name__}."
                )
            paramwise = {
                "constructor": "octvideo.optimizers.paramwise_optimizer.SwinOptimizerParamwiseConstructor",
                "cfg": legacy_paramwise_cfg,
            }

        if paramwise is not None:
            if not isinstance(paramwise, dict):
                raise TypeError(f"{config_path}.paramwise must be a dict, got {type(paramwise).__name__}.")
            constructor_name = paramwise.get(
                'constructor',
                "octvideo.optimizers.paramwise_optimizer.SwinOptimizerParamwiseConstructor",
            )
            if not isinstance(constructor_name, str) or len(constructor_name) == 0:
                raise ValueError(f"{config_path}.paramwise.constructor must be a non-empty string.")
            paramwise_cfg = copy.deepcopy(paramwise.get('cfg', None))
            if not isinstance(paramwise_cfg, dict) or len(paramwise_cfg) == 0:
                raise ValueError(f"{config_path}.paramwise.cfg must be a non-empty dict.")
            parsed_paramwise = {
                "constructor": constructor_name,
                "cfg": paramwise_cfg,
            }
        else:
            parsed_paramwise = None

        return {
            "name": name,
            "args": args,
            "paramwise": parsed_paramwise,
        }

    def _build_param_groups(self, base_lr, base_weight_decay, paramwise_constructor_name, paramwise_cfg):
        if self.mix_precision_mode == 'inflat_all':
            raise ValueError(
                "optimizer.paramwise is not supported with mix_precision_mode='inflat_all' because "
                "master params are flattened into a single tensor. Please use 'amp' or None."
            )

        paramwise_ctor = self._resolve_optimizer_ctor(paramwise_constructor_name)
        constructor = paramwise_ctor(
            base_lr=base_lr,
            base_weight_decay=base_weight_decay,
            paramwise_cfg=paramwise_cfg,
        )
        param_groups = []
        for model_name, model in self.models.items():
            constructor.add_params(param_groups, model, prefix=model_name)
        return param_groups

    def _log_param_groups(self, param_groups):
        if not self.is_master:
            return
        # print(f"\n[Optimizer] Param groups: {len(param_groups)}")
        for idx, group in enumerate(param_groups):
            n_params = sum(p.numel() for p in group["params"])
            lr = group.get("lr", None)
            wd = group.get("weight_decay", None)
            # print(f"  - group {idx:04d}: #params={n_params}, lr={lr}, weight_decay={wd}")

    def _write_optimizer_param_groups(self):
        if not self.is_master:
            return

        param_to_name = {}
        for model_name, model in self.models.items():
            for name, param in model.named_parameters():
                param_to_name[id(param)] = f'{model_name}.{name}'

        lines = []
        lines.append(f'optimizer: {self.optimizer.__class__.__module__}.{self.optimizer.__class__.__name__}')
        lines.append(f'num_param_groups: {len(self.optimizer.param_groups)}')
        lines.append('')

        for group_idx, group in enumerate(self.optimizer.param_groups):
            params = list(group.get('params', []))
            names = group.get('param_names', None)
            if names is None:
                name = group.get('param_name', None)
                names = [name] if name is not None and len(params) == 1 else []
            if len(names) != len(params):
                names = [param_to_name.get(id(param), f'<unnamed_param_{i}>') for i, param in enumerate(params)]

            if 'use_muon' in group:
                optimizer_name = 'muon' if bool(group.get('use_muon', False)) else 'adamw'
            else:
                optimizer_name = self.optimizer.__class__.__name__.lower()
            n_params = sum(param.numel() for param in params)
            lines.append(
                f'group {group_idx}: optimizer={optimizer_name}, '
                f'use_muon={bool(group.get("use_muon", False))}, '
                f'lr={group.get("lr", None)}, '
                f'weight_decay={group.get("weight_decay", None)}, '
                f'tensors={len(params)}, params={n_params}'
            )
            for name, param in zip(names, params):
                shape = 'x'.join(str(v) for v in param.shape)
                lines.append(f'  - {optimizer_name}: {name}, shape=({shape}), numel={param.numel()}')
            lines.append('')

        os.makedirs(self.output_dir, exist_ok=True)
        with open(os.path.join(self.output_dir, 'optimizer_param_groups.txt'), 'w') as f:
            f.write('\n'.join(lines).rstrip() + '\n')

    def _optimizer_parameter_names(self):
        """Return optimizer parameter names in serialized group order."""
        param_to_name = {}
        for model_name, model in self.models.items():
            for name, param in model.named_parameters():
                param_to_name[id(param)] = f'{model_name}.{name}'

        names = []
        for group in self.optimizer.param_groups:
            names.append([
                param_to_name.get(id(param))
                for param in group.get('params', [])
            ])
        return names

    @staticmethod
    def _checkpoint_parameter_names(model, checkpoint):
        """Get checkpoint parameter names, preserving checkpoint order."""
        parameter_names = {name for name, _ in model.named_parameters()}
        return [name for name in checkpoint if name in parameter_names]

    def _load_optimizer_state_compatible(self, optimizer_state, checkpoint_parameter_names):
        """Load optimizer state while allowing newly added model parameters.

        Older checkpoints do not contain parameter names in AdamW's state dict.
        Their parameter order is recovered from the corresponding model checkpoint;
        matching names retain their state and new parameters are left without state.
        PyTorch then lazily initializes zero Adam moments on their first update.
        """
        current_state = self.optimizer.state_dict()
        current_names_by_group = self._optimizer_parameter_names()
        old_groups = optimizer_state.get('param_groups', [])
        old_state = optimizer_state.get('state', {})

        old_parameter_names = []
        for model_name in self.models:
            old_parameter_names.extend(
                f'{model_name}.{name}'
                for name in checkpoint_parameter_names.get(model_name, ())
            )

        old_ids = [
            param_id
            for group in old_groups
            for param_id in group.get('params', [])
        ]
        new_ids = [
            param_id
            for group in current_state.get('param_groups', [])
            for param_id in group.get('params', [])
        ]

        if len(old_ids) != len(old_parameter_names):
            # Legacy optimizers may omit frozen parameters even though the
            # paramwise constructor includes every named parameter.
            old_parameter_names = []
            for model_name, model in self.models.items():
                old_parameter_names.extend(
                    f'{model_name}.{name}'
                    for name, param in model.named_parameters()
                    if param.requires_grad
                    and name in checkpoint_parameter_names.get(model_name, ())
                )
            if len(old_ids) != len(old_parameter_names):
                raise RuntimeError(
                    'Cannot migrate optimizer state: old optimizer parameter count '
                    f'({len(old_ids)}) does not match checkpoint parameter count '
                    f'({len(old_parameter_names)}).'
                )

        if len(new_ids) != sum(len(group) for group in current_names_by_group):
            raise RuntimeError(
                'Cannot migrate optimizer state: current optimizer parameter names '
                'do not match optimizer parameter groups.'
            )

        old_name_to_id = dict(zip(old_parameter_names, old_ids))
        old_id_to_group = {}
        for group in old_groups:
            for param_id in group.get('params', []):
                old_id_to_group[param_id] = group

        migrated = {
            'state': {},
            'param_groups': copy.deepcopy(current_state['param_groups']),
        }

        matched_names = set()
        for current_group, names in zip(migrated['param_groups'], current_names_by_group):
            # The current AdamW paramwise constructor creates one group per
            # tensor. Preserve its old hyperparameters when that tensor exists.
            if len(names) == 1 and names[0] in old_name_to_id:
                matched_names.add(names[0])
                old_id = old_name_to_id[names[0]]
                old_group = old_id_to_group[old_id]
                for key, value in old_group.items():
                    if key != 'params':
                        current_group[key] = copy.deepcopy(value)

                if old_id in old_state:
                    new_id = current_group['params'][0]
                    migrated['state'][new_id] = old_state[old_id]

        self.optimizer.load_state_dict(migrated)
        if self.is_master:
            current_names = {
                name for group in current_names_by_group for name in group if name is not None
            }
            print(
                f'\n  Migrated optimizer state: preserved {len(matched_names)} parameters; '
                f'initialized {len(current_names - matched_names)} new parameters.'
            )

    def _build_optimizer(self):
        parsed_cfg = self._parse_optimizer_config(self.optimizer_config)
        opt_name = parsed_cfg['name']
        opt_args = parsed_cfg['args']
        paramwise = parsed_cfg['paramwise']
        optimizer_ctor = self._resolve_optimizer_ctor(opt_name)

        # Param-wise route: build param groups in trainer, then call optimizer ctor.
        if paramwise is not None:
            if 'lr' not in opt_args:
                raise ValueError("optimizer.args.lr is required when using optimizer.paramwise.")
            base_lr = opt_args['lr']
            base_weight_decay = opt_args.get('weight_decay', None)
            param_groups = self._build_param_groups(
                base_lr,
                base_weight_decay,
                paramwise['constructor'],
                paramwise['cfg'],
            )
            self._log_param_groups(param_groups)

            # Backward compatibility with legacy helper name in configs.
            if opt_name.endswith('paramwise_adamw') or opt_name == 'paramwise_adamw':
                if self.is_master:
                    print("[Optimizer] Using AdamW for legacy paramwise_adamw config.")
                optimizer_ctor = torch.optim.AdamW
            return optimizer_ctor(param_groups, **opt_args)

        # Legacy route: no paramwise config.
        return optimizer_ctor(self.master_params, **opt_args)

    def _precision_mode_for_contract(self) -> str:
        if self.mix_precision_mode is None:
            return "none"
        if self.mix_precision_mode in ("amp", "inflat_all"):
            return self.mix_precision_mode
        raise ValueError(f"Unsupported mix_precision_mode: {self.mix_precision_mode}")

    def _apply_and_check_training_precision(self) -> None:
        """
        Apply model-owned precision layout and enforce strict contract.

        IMPORTANT: Trainer must NOT call model.to(dtype)/half()/bfloat16() to change
        Parameter dtypes. Parameter dtype and layer-wise precision are model-owned.
        """
        mode = self._precision_mode_for_contract()
        compute_dtype = self.mix_precision_dtype

        need_adapter = (mode == "inflat_all") and (compute_dtype in (torch.float16, torch.bfloat16))
        for name, model in self.models.items():
            # Simplified strict check: inflat_all + (fp16/bf16) requires explicit opt-in via base class.
            if need_adapter and not isinstance(model, PrecisionConvertibleModel):
                raise TypeError(
                    f"Model '{name}' ({model.__class__.__name__}) must inherit PrecisionConvertibleModel for "
                    f"inflat_all + {compute_dtype}."
                )

            if need_adapter:
                # Minimal contract: ask model to convert itself; then enforce dtype invariant.
                model.convert_model_to(compute_dtype)

    def prepare_dataloader(self, num_workers):
        """
        Prepare dataloader.
        """
        if num_workers == -1:
            num_workers = int(np.ceil(os.cpu_count() / max(torch.cuda.device_count(), 1)))
        persistent_workers = num_workers > 0
        self.data_sampler = InfSampler(
            dataset=self.dataset,
            shuffle=True,
        ) if self.world_size <= 1 else DistributedInfSampler(
            dataset=self.dataset,
            shuffle=True,
        )
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size_per_gpu,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=persistent_workers,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
            sampler=self.data_sampler,
        )
        self.data_iterator = iter(self.dataloader)

    def prepare_val_dataloader(self, **kwargs):
        """
        Prepare validation dataloader. Override for custom behavior.
        """
        from torch.utils.data import DistributedSampler, SequentialSampler
        num_workers = kwargs.get('val_dataloader_num_workers', None)
        if num_workers is None:
            num_workers = getattr(
                self.val_dataset,
                'val_dataloader_num_workers',
                getattr(self.val_dataset, 'dataloader_num_workers', min(4, int(np.ceil(os.cpu_count() / max(torch.cuda.device_count(), 1))))),
            )
        elif num_workers == -1:
            num_workers = int(np.ceil(os.cpu_count() / max(torch.cuda.device_count(), 1)))
        if self.world_size > 1:
            val_sampler = DistributedSampler(self.val_dataset, shuffle=False)
        else:
            val_sampler = SequentialSampler(self.val_dataset)
        self.val_dataloader = DataLoader(
            self.val_dataset,
            batch_size=self.val_batch_size_per_gpu,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
            persistent_workers=False,
            collate_fn=self.val_dataset.collate_fn if hasattr(self.val_dataset, 'collate_fn') else None,
            sampler=val_sampler,
        )

    def _master_params_to_state_dicts(self, master_params):
        """
        Convert master params to dict of state_dicts.
        """
        if self.mix_precision_mode == 'inflat_all':
            master_params = unflatten_master_params(self.model_params, master_params)
        state_dicts = {name: model.state_dict() for name, model in self.models.items()}
        master_params_names = sum(
            [[(name, n) for n, p in model.named_parameters() if p.requires_grad] for name, model in self.models.items()]
        , [])
        for i, (model_name, param_name) in enumerate(master_params_names):
            state_dicts[model_name][param_name] = master_params[i]
        return state_dicts

    def _state_dicts_to_master_params(self, master_params, state_dicts):
        """
        Convert a state_dict to master params.
        """
        master_params_names = sum(
            [[(name, n) for n, p in model.named_parameters() if p.requires_grad] for name, model in self.models.items()]
        , [])
        params = [state_dicts[name][param_name] for name, param_name in master_params_names]
        if self.mix_precision_mode == 'inflat_all':
            model_params_to_master_params(params, master_params)
        else:
            for i, param in enumerate(params):
                master_params[i].data.copy_(param.data)

    def _merge_resume_model_state(self, model_name, model, checkpoint, *, checkpoint_label):
        current = model.state_dict()
        current_keys = set(current)
        checkpoint_keys = set(checkpoint)
        unexpected = sorted(checkpoint_keys - current_keys)
        if unexpected:
            raise RuntimeError(
                f'{checkpoint_label} for model {model_name!r} has unexpected keys: {unexpected}.'
            )

        mismatched = sorted(
            key
            for key in checkpoint_keys & current_keys
            if checkpoint[key].shape != current[key].shape
        )
        if mismatched:
            details = [
                f'{key}: checkpoint={tuple(checkpoint[key].shape)}, model={tuple(current[key].shape)}'
                for key in mismatched
            ]
            raise RuntimeError(
                f'{checkpoint_label} for model {model_name!r} has shape mismatches: {details}.'
            )

        missing = sorted(current_keys - checkpoint_keys)
        allowed_prefixes = self.resume_missing_key_prefixes.get(model_name, ())
        disallowed = [
            key for key in missing
            if not any(key.startswith(prefix) for prefix in allowed_prefixes)
        ]
        if disallowed:
            raise RuntimeError(
                f'{checkpoint_label} for model {model_name!r} is missing non-whitelisted '
                f'keys: {disallowed}.'
            )

        merged = dict(current)
        merged.update(checkpoint)
        if missing and self.is_master:
            print(
                f'\n  {checkpoint_label}: initialized {len(missing)} new '
                f'{model_name} keys from the current model: {missing}'
            )
        return merged

    def _extra_checkpoint_models(self):
        """Return auxiliary models that are saved outside ``self.models``."""
        return {}

    def _extra_checkpoint_state(self):
        """Return auxiliary state entries to add to the misc checkpoint."""
        return {}

    def _load_extra_checkpoint_state(self, checkpoint):
        """Load auxiliary state entries from a misc checkpoint."""
        return

    def _should_restore_optimizer_state(self, optimizer_state):
        """Return whether the main optimizer state can be restored."""
        del optimizer_state
        return True

    def load(self, load_dir, step=0):
        """
        Load a checkpoint.
        Should be called by all processes.
        """
        if self.is_master:
            print(f'\nLoading checkpoint from step {step}...', end='')
            
        model_ckpts = {}
        checkpoint_parameter_names = {}
        for name, model in self.models.items():
            model_ckpt = torch.load(read_file_dist(os.path.join(load_dir, 'ckpts', f'{name}_step{step:07d}.pt')), map_location=self.device, weights_only=True)
            checkpoint_parameter_names[name] = self._checkpoint_parameter_names(model, model_ckpt)
            model_ckpt = self._merge_resume_model_state(
                name,
                model,
                model_ckpt,
                checkpoint_label='model checkpoint',
            )
            model_ckpts[name] = model_ckpt
            model.load_state_dict(model_ckpt)
        self._state_dicts_to_master_params(self.master_params, model_ckpts)
        del model_ckpts

        if self.ema_rate is not None and self.is_master:
            for i, ema_rate in enumerate(self.ema_rate):
                ema_ckpts = {}
                for name, model in self.models.items():
                    ema_ckpt = torch.load(os.path.join(load_dir, 'ckpts', f'{name}_ema{ema_rate}_step{step:07d}.pt'), map_location=self.device, weights_only=True)
                    ema_ckpt = self._merge_resume_model_state(
                        name,
                        model,
                        ema_ckpt,
                        checkpoint_label=f'EMA {ema_rate} checkpoint',
                    )
                    ema_ckpts[name] = ema_ckpt
                self._state_dicts_to_master_params(self.ema_params[i], ema_ckpts)
                del ema_ckpts

        misc_ckpt = torch.load(read_file_dist(os.path.join(load_dir, 'ckpts', f'misc_step{step:07d}.pt')), map_location=torch.device('cpu'), weights_only=False)
        for name, model in self._extra_checkpoint_models().items():
            extra_path = read_file_dist(os.path.join(load_dir, 'ckpts', f'{name}_step{step:07d}.pt'))
            extra_state = torch.load(extra_path, map_location=self.device, weights_only=True)
            model.load_state_dict(extra_state)
        optimizer_state = misc_ckpt['optimizer']
        restore_optimizer_state = (
            not self.reset_optimizer_state_on_resume
            and self._should_restore_optimizer_state(optimizer_state)
        )
        optimizer_state_status = 'restored' if restore_optimizer_state else 'reset'
        if self.reset_optimizer_state_on_resume:
            if self.is_master:
                print(
                    f'\n  reset optimizer state and scheduler; '
                    f'step starts from {misc_ckpt["step"]}'
                )
        elif not restore_optimizer_state:
            optimizer_state_status = 'skipped'
            if self.is_master:
                print(
                    '\n  skipped incompatible main optimizer state; '
                    'model, step, sampler, and auxiliary checkpoint state are restored.'
                )
        else:
            current_optimizer_parameter_count = sum(
                len(group.get('params', [])) for group in self.optimizer.param_groups
            )
            old_optimizer_parameter_count = sum(
                len(group.get('params', []))
                for group in optimizer_state.get('param_groups', [])
            )
            if current_optimizer_parameter_count == old_optimizer_parameter_count:
                self.optimizer.load_state_dict(optimizer_state)
            else:
                self._load_optimizer_state_compatible(
                    optimizer_state,
                    checkpoint_parameter_names,
                )
        self.step = misc_ckpt['step']
        self.data_sampler.load_state_dict(misc_ckpt['data_sampler'])
        if self.mix_precision_mode == 'amp' and self.mix_precision_dtype == torch.float16:
            self.scaler.load_state_dict(misc_ckpt['scaler'])
        elif self.mix_precision_mode == 'inflat_all' and self.mix_precision_dtype == torch.float16:
            self.log_scale = misc_ckpt['log_scale']
        if self.lr_scheduler_config is not None and restore_optimizer_state:
            self.lr_scheduler.load_state_dict(misc_ckpt['lr_scheduler'])
        if self.is_master:
            print(
                f'\n  optimizer={self.optimizer.__class__.__name__} '
                f'state={optimizer_state_status} '
                f'lr={self.optimizer.param_groups[0]["lr"]:.6g}',
                flush=True,
            )
        if self.elastic_controller_config is not None:
            self.elastic_controller.load_state_dict(misc_ckpt['elastic_controller'])
        if self.grad_clip is not None and not isinstance(self.grad_clip, float):
            self.grad_clip.load_state_dict(misc_ckpt['grad_clip'])
        self._load_extra_checkpoint_state(misc_ckpt)
        del misc_ckpt

        # Re-apply model-owned precision layout after state_dict load (often fp32),
        # then sync master -> model (inflat_all) so model params match updated master.
        self._apply_and_check_training_precision()
        if self.mix_precision_mode == 'inflat_all':
            master_params_to_model_params(self.model_params, self.master_params)

        if self.world_size > 1:
            dist.barrier()
        if self.is_master:
            print(' Done.')

        if self.world_size > 1:
            self.check_ddp()

    def save(self, non_blocking=True):
        """
        Save a checkpoint.
        Should be called only by the rank 0 process.
        """
        assert self.is_master, 'save() should be called only by the rank 0 process.'
        print(f'\nSaving checkpoint at step {self.step}...', end='')
        
        model_ckpts = self._master_params_to_state_dicts(self.master_params)
        for name, model_ckpt in model_ckpts.items():
            model_ckpt = {k: v.cpu() for k, v in model_ckpt.items()}  # Move to CPU for saving
            if non_blocking:
                threading.Thread(
                    target=torch.save,
                    args=(model_ckpt, os.path.join(self.output_dir, 'ckpts', f'{name}_step{self.step:07d}.pt')),
                ).start()
            else:
                torch.save(model_ckpt, os.path.join(self.output_dir, 'ckpts', f'{name}_step{self.step:07d}.pt'))
        
        if self.ema_rate is not None:
            for i, ema_rate in enumerate(self.ema_rate):
                ema_ckpts = self._master_params_to_state_dicts(self.ema_params[i])
                for name, ema_ckpt in ema_ckpts.items():
                    ema_ckpt = {k: v.cpu() for k, v in ema_ckpt.items()}  # Move to CPU for saving
                    if non_blocking:
                        threading.Thread(
                            target=torch.save,
                            args=(ema_ckpt, os.path.join(self.output_dir, 'ckpts', f'{name}_ema{ema_rate}_step{self.step:07d}.pt')),
                        ).start()
                    else:
                        torch.save(ema_ckpt, os.path.join(self.output_dir, 'ckpts', f'{name}_ema{ema_rate}_step{self.step:07d}.pt'))

        for name, model in self._extra_checkpoint_models().items():
            extra_ckpt = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            path = os.path.join(self.output_dir, 'ckpts', f'{name}_step{self.step:07d}.pt')
            if non_blocking:
                threading.Thread(target=torch.save, args=(extra_ckpt, path)).start()
            else:
                torch.save(extra_ckpt, path)

        misc_ckpt = {
            'optimizer': self.optimizer.state_dict(),
            'step': self.step,
            'data_sampler': self.data_sampler.state_dict(),
        }
        if self.mix_precision_mode == 'amp' and self.mix_precision_dtype == torch.float16:
            misc_ckpt['scaler'] = self.scaler.state_dict()
        elif self.mix_precision_mode == 'inflat_all' and self.mix_precision_dtype == torch.float16:
            misc_ckpt['log_scale'] = self.log_scale
        if self.lr_scheduler_config is not None:
            misc_ckpt['lr_scheduler'] = self.lr_scheduler.state_dict()
        if self.elastic_controller_config is not None:
            misc_ckpt['elastic_controller'] = self.elastic_controller.state_dict()
        if self.grad_clip is not None and not isinstance(self.grad_clip, float):
            misc_ckpt['grad_clip'] = self.grad_clip.state_dict()
        misc_ckpt.update(self._extra_checkpoint_state())
        if non_blocking:
            threading.Thread(
                target=torch.save,
                args=(misc_ckpt, os.path.join(self.output_dir, 'ckpts', f'misc_step{self.step:07d}.pt')),
            ).start()
        else:
            torch.save(misc_ckpt, os.path.join(self.output_dir, 'ckpts', f'misc_step{self.step:07d}.pt'))
        print(' Done.')

    def finetune_from(self, finetune_ckpt):
        """
        Finetune from a checkpoint.
        Should be called by all processes.
        """
        if self.is_master:
            print('\nFinetuning from:')
            for name, path in finetune_ckpt.items():
                print(f'  - {name}: {path}')
        
        model_ckpts = {}
        for name, model in self.models.items():
            model_state_dict = model.state_dict()
            if name in finetune_ckpt:
                model_ckpt = torch.load(read_file_dist(finetune_ckpt[name]), map_location=self.device, weights_only=True)
                for k, v in model_ckpt.items():
                    if k not in model_state_dict:
                        if self.is_master:
                            print(f'Warning: {k} not found in model_state_dict, skipped.')
                        model_ckpt[k] = None
                    elif model_ckpt[k].shape != model_state_dict[k].shape:
                        if self.is_master:
                            print(f'Warning: {k} shape mismatch, {model_ckpt[k].shape} vs {model_state_dict[k].shape}, skipped.')
                        model_ckpt[k] = model_state_dict[k]
                model_ckpt = {k: v for k, v in model_ckpt.items() if v is not None}
                model_ckpts[name] = model_ckpt
                model.load_state_dict(model_ckpt)
            else:
                if self.is_master:
                    print(f'Warning: {name} not found in finetune_ckpt, skipped.')
                model_ckpts[name] = model_state_dict
        self._state_dicts_to_master_params(self.master_params, model_ckpts)
        if self.ema_rate is not None and self.is_master:
            for i, ema_rate in enumerate(self.ema_rate):
                self._state_dicts_to_master_params(self.ema_params[i], model_ckpts)
        del model_ckpts

        # Re-apply model-owned precision layout after finetune load, then sync master -> model.
        self._apply_and_check_training_precision()
        if self.mix_precision_mode == 'inflat_all':
            master_params_to_model_params(self.model_params, self.master_params)

        if self.world_size > 1:
            dist.barrier()
        if self.is_master:
            print('Done.')

        if self.world_size > 1:
            self.check_ddp()

    def evaluate(self, **kwargs):
        """
        Periodic evaluation hook, called every i_eval steps during training.
        Override this for task-specific evaluation (e.g., computing validation metrics).
        By default, calls self.snapshot() for backward compatibility with generative tasks.
        """
        self.snapshot(**kwargs)

    def on_training_start(self):
        """
        Hook called at the beginning of run().
        Override to customize behavior. Default: snapshot dataset and initial model samples.
        """
        if self.is_master:
            self.snapshot_dataset(batch_size=self.snapshot_batch_size)
        if self.step == 0:
            self.evaluate(suffix='init', batch_size=self.snapshot_batch_size)
        else:
            self.evaluate(suffix=f'resume_step{self.step:07d}', batch_size=self.snapshot_batch_size)

    def on_training_end(self):
        """
        Hook called at the end of run().
        Override to customize behavior. Default: run a final snapshot.
        """
        self.evaluate(suffix='final', batch_size=self.snapshot_batch_size)

    @abstractmethod
    def run_snapshot(self, num_samples, batch_size=4, verbose=False, **kwargs):
        """
        Run a snapshot of the model. Used by snapshot() for generative tasks.
        """
        pass

    @torch.no_grad()
    def visualize_sample(self, sample):
        """
        Convert a sample to an image.
        """
        if hasattr(self.dataset, 'visualize_sample'):
            return self.dataset.visualize_sample(sample)
        else:
            return sample

    @torch.no_grad()
    def snapshot_dataset(self, num_samples=100, batch_size=4):
        """
        Sample images from the dataset.
        """
        dataloader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=batch_size,
            num_workers=1,
            shuffle=True,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
        )
        save_cfg = {}
        for i in range(0, num_samples, batch_size):
            data = next(iter(dataloader))
            data = {k: v[:min(num_samples - i, batch_size)] for k, v in data.items()}
            data = recursive_to_device(data, self.device)
            vis = self.visualize_sample(data)
            if isinstance(vis, dict):
                for k, v in vis.items():
                    if f'dataset_{k}' not in save_cfg:
                        save_cfg[f'dataset_{k}'] = []
                    save_cfg[f'dataset_{k}'].append(v)
            else:
                if 'dataset' not in save_cfg:
                    save_cfg['dataset'] = []
                save_cfg['dataset'].append(vis)
        for name, image in save_cfg.items():
            utils.save_image(
                torch.cat(image, dim=0),
                os.path.join(self.output_dir, 'samples', f'{name}.jpg'),
                nrow=int(np.sqrt(num_samples)),
                normalize=True,
                value_range=self.dataset.value_range,
            )

    @torch.no_grad()
    def snapshot(self, suffix=None, num_samples=64, batch_size=4, verbose=False):
        """
        Sample images from the model.
        NOTE: This function should be called by all processes.
        """
        if self.is_master:
            print(f'\nSampling {num_samples} images...', end='')

        if suffix is None:
            suffix = f'step{self.step:07d}'

        # Assign tasks
        num_samples_per_process = int(np.ceil(num_samples / self.world_size))
        amp_context = partial(torch.autocast, device_type='cuda', dtype=self.mix_precision_dtype) if self.mix_precision_mode == 'amp' else nullcontext
        with amp_context():
            samples = self.run_snapshot(num_samples_per_process, batch_size=batch_size, verbose=verbose)

        # Preprocess images
        for key in list(samples.keys()):
            if samples[key]['type'] == 'sample':
                vis = self.visualize_sample(samples[key]['value'])
                if isinstance(vis, dict):
                    for k, v in vis.items():
                        samples[f'{key}_{k}'] = {'value': v, 'type': 'image'}
                    del samples[key]
                else:
                    samples[key] = {'value': vis, 'type': 'image'}

        # Gather results
        if self.world_size > 1:
            for key in samples.keys():
                samples[key]['value'] = samples[key]['value'].contiguous()
                if self.is_master:
                    all_images = [torch.empty_like(samples[key]['value']) for _ in range(self.world_size)]
                else:
                    all_images = []
                dist.gather(samples[key]['value'], all_images, dst=0)
                if self.is_master:
                    samples[key]['value'] = torch.cat(all_images, dim=0)[:num_samples]

        # Save images
        if self.is_master:
            os.makedirs(os.path.join(self.output_dir, 'samples', suffix), exist_ok=True)
            for key in samples.keys():
                if samples[key]['type'] == 'image':
                    utils.save_image(
                        samples[key]['value'],
                        os.path.join(self.output_dir, 'samples', suffix, f'{key}_{suffix}.jpg'),
                        nrow=int(np.sqrt(num_samples)),
                        normalize=True,
                        value_range=self.dataset.value_range,
                    )
                elif samples[key]['type'] == 'number':
                    min = samples[key]['value'].min()
                    max = samples[key]['value'].max()
                    images = (samples[key]['value'] - min) / (max - min)
                    images = utils.make_grid(
                        images,
                        nrow=int(np.sqrt(num_samples)),
                        normalize=False,
                    )
                    save_image_with_notes(
                        images,
                        os.path.join(self.output_dir, 'samples', suffix, f'{key}_{suffix}.jpg'),
                        notes=f'{key} min: {min}, max: {max}',
                    )

        if self.is_master:
            print(' Done.')

    def update_ema(self):
        """
        Update exponential moving average.
        Should only be called by the rank 0 process.
        No-op if EMA is disabled.
        """
        if self.ema_rate is None:
            return
        assert self.is_master, 'update_ema() should be called only by the rank 0 process.'
        for i, ema_rate in enumerate(self.ema_rate):
            for master_param, ema_param in zip(self.master_params, self.ema_params[i]):
                ema_param.detach().mul_(ema_rate).add_(master_param, alpha=1.0 - ema_rate)

    def check_ddp(self):
        """
        Check if DDP is working properly.
        Should be called by all process.
        """
        if self.is_master:
            print('\nPerforming DDP check...')

        if self.is_master:
            print('Checking if parameters are consistent across processes...')
        dist.barrier()
        try:
            for p in self.master_params:
                # split to avoid OOM
                for i in range(0, p.numel(), 10000000):
                    sub_size = min(10000000, p.numel() - i)
                    sub_p = p.detach().view(-1)[i:i+sub_size]
                    # gather from all processes
                    sub_p_gather = [torch.empty_like(sub_p) for _ in range(self.world_size)]
                    dist.all_gather(sub_p_gather, sub_p)
                    # check if equal
                    assert all([torch.equal(sub_p, sub_p_gather[i]) for i in range(self.world_size)]), 'parameters are not consistent across processes'
        except AssertionError as e:
            if self.is_master:
                print(f'\n\033[91mError: {e}\033[0m')
                print('DDP check failed.')
            raise e

        dist.barrier()
        if self.is_master:
            print('Done.')

    @abstractmethod
    def training_losses(**mb_data):
        """
        Compute training losses.
        """
        pass

    def load_data(self):
        """
        Load one full batch from the training iterator (one microbatch for gradient accumulation).
        """
        if self.prefetch_data:
            if self._data_prefetched is None:
                self._data_prefetched = recursive_to_device(next(self.data_iterator), self.device, non_blocking=True)
            data = self._data_prefetched
            self._data_prefetched = recursive_to_device(next(self.data_iterator), self.device, non_blocking=True)
        else:
            data = recursive_to_device(next(self.data_iterator), self.device, non_blocking=True)

        if not isinstance(data, dict):
            raise ValueError('Training batch must be a dict.')
        return data

    def run_step(self):
        """
        Run one optimizer step: accumulate gradients over ``gradient_accumulation_steps`` full batches,
        then clip (optional), optimizer step, and LR scheduler step.
        """
        step_log = {'loss': {}, 'status': {}}
        amp_context = partial(torch.autocast, device_type='cuda', dtype=self.mix_precision_dtype) if self.mix_precision_mode == 'amp' else nullcontext
        elastic_controller_context = self.elastic_controller.record if self.elastic_controller_config is not None else nullcontext

        # Train
        losses = []
        statuses = []
        elastic_controller_logs = []
        zero_grad_time = 0.0
        load_time = 0.0
        training_time = 0.0
        backward_time = 0.0
        log_item_time = 0.0
        optimizer_time = 0.0
        ema_time = 0.0
        self._memory_profile_stage('step_start')
        self._sync_timing()
        t0 = time.time()
        zero_grad(self.model_params)
        self._sync_timing()
        zero_grad_time += time.time() - t0
        g = self.gradient_accumulation_steps
        for i in range(g):
            self._sync_timing()
            t0 = time.time()
            mb_data = self.load_data()
            self._sync_timing()
            load_time += time.time() - t0
            self._memory_profile_stage('after_load_batch')
            ## DDP: no gradient sync until the last microbatch in this optimizer step
            sync_contexts = [self.training_models[name].no_sync for name in self.training_models] if i != g - 1 and self.world_size > 1 else [nullcontext]
            with nested_contexts(*sync_contexts), elastic_controller_context():
                with amp_context():
                    self._sync_timing()
                    t0 = time.time()
                    loss, status = self.training_losses(**mb_data)
                    l = loss['loss'] / g
                    self._sync_timing()
                    training_time += time.time() - t0
                ## backward
                self._sync_timing()
                t0 = time.time()
                if self.mix_precision_mode == 'amp' and self.mix_precision_dtype == torch.float16:
                    self.scaler.scale(l).backward()
                elif self.mix_precision_mode == 'inflat_all' and self.mix_precision_dtype == torch.float16:
                    scaled_l = l * (2 ** self.log_scale)
                    scaled_l.backward()
                else:
                    l.backward()
                self._sync_timing()
                backward_time += time.time() - t0
                self._memory_profile_stage('after_backward')
            ## log
            self._sync_timing()
            t0 = time.time()
            losses.append(dict_foreach(loss, lambda x: x.item() if isinstance(x, torch.Tensor) else x))
            statuses.append(dict_foreach(status, lambda x: x.item() if isinstance(x, torch.Tensor) else x))
            self._sync_timing()
            log_item_time += time.time() - t0
            if self.elastic_controller_config is not None:
                elastic_controller_logs.append(self.elastic_controller.log())
        ## gradient clip
        if self.grad_clip is not None:
            if self.mix_precision_mode == 'amp' and self.mix_precision_dtype == torch.float16:
                self.scaler.unscale_(self.optimizer)
            elif self.mix_precision_mode == 'inflat_all':
                model_grads_to_master_grads(self.model_params, self.master_params)
                if self.mix_precision_dtype == torch.float16:
                    self.master_params[0].grad.mul_(1.0 / (2 ** self.log_scale))
            if isinstance(self.grad_clip, float):
                grad_norm = torch.nn.utils.clip_grad_norm_(self.master_params, self.grad_clip)
            else:
                grad_norm = self.grad_clip(self.master_params)
            if torch.isfinite(grad_norm):
                statuses[-1]['grad_norm'] = grad_norm.item()
        elif self.log_grad_norm:
            grad_norm = self._total_grad_norm(self.model_params)
            if self.mix_precision_mode == 'amp' and self.mix_precision_dtype == torch.float16:
                grad_norm = grad_norm / self.scaler.get_scale()
            elif self.mix_precision_mode == 'inflat_all' and self.mix_precision_dtype == torch.float16:
                grad_norm = grad_norm / (2 ** self.log_scale)
            if torch.isfinite(grad_norm):
                statuses[-1]['grad_norm'] = grad_norm.item()
        ## step
        self._sync_timing()
        t0 = time.time()
        if self.mix_precision_mode == 'amp' and self.mix_precision_dtype == torch.float16:
            prev_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        elif self.mix_precision_mode == 'inflat_all':
            if self.mix_precision_dtype == torch.float16:
                prev_scale = 2 ** self.log_scale
                if not self._has_nonfinite_grad(self.model_params):
                    if self.grad_clip is None:
                        model_grads_to_master_grads(self.model_params, self.master_params)
                        self.master_params[0].grad.mul_(1.0 / (2 ** self.log_scale))
                    self.optimizer.step()
                    master_params_to_model_params(self.model_params, self.master_params)
                    self.log_scale += self.fp16_scale_growth
                else:
                    self.log_scale -= 1
            else:
                prev_scale = 1.0
                if self.grad_clip is None:
                    model_grads_to_master_grads(self.model_params, self.master_params)
                if not self._has_nonfinite_grad(self.master_params):
                    self.optimizer.step()
                    master_params_to_model_params(self.model_params, self.master_params)
                else:
                    print('\n\033[93mWarning: NaN detected in gradients. Skipping update.\033[0m')
        else:
            prev_scale = 1.0
            if not self._has_nonfinite_grad(self.model_params):
                self.optimizer.step()
            else:
                print('\n\033[93mWarning: NaN detected in gradients. Skipping update.\033[0m') 
        self._sync_timing()
        optimizer_time += time.time() - t0
        self._memory_profile_stage('after_optimizer')
        optimizer_status = getattr(self.optimizer, 'last_step_status', None)
        if optimizer_status:
            statuses[-1].update(optimizer_status)
        ## adjust learning rate
        if self.lr_scheduler_config is not None:
            if self._should_step_lr_scheduler(self.step + 1):
                self.lr_scheduler.step()
        statuses[-1]['lr'] = self.optimizer.param_groups[0]['lr']

        # Logs
        step_log['loss'] = dict_reduce(losses, lambda x: np.mean(x))
        step_log['status'] = dict_reduce(statuses, lambda x: np.mean(x), special_func={'min': lambda x: np.min(x), 'max': lambda x: np.max(x)})
        step_log['status']['time_load_data'] = load_time
        step_log['status']['time_training_losses'] = training_time
        step_log['status']['time_backward'] = backward_time
        step_log['status']['time_optimizer'] = optimizer_time
        if self.elastic_controller_config is not None:
            step_log['elastic'] = dict_reduce(elastic_controller_logs, lambda x: np.mean(x))
        if self.grad_clip is not None:
            step_log['grad_clip'] = self.grad_clip if isinstance(self.grad_clip, float) else self.grad_clip.log()
            
        # Check grad and norm of each param
        if self.log_param_stats or self.log_detail == 'debug':
            param_norms = {}
            param_grads = {}
            for model_name, model in self.models.items():
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        param_norms[f'{model_name}.{name}'] = param.norm().item()
                        if param.grad is not None and torch.isfinite(param.grad).all():
                            param_grads[f'{model_name}.{name}'] = param.grad.norm().item() / prev_scale
            step_log['param_norms'] = param_norms
            step_log['param_grads'] = param_grads

        # Update exponential moving average
        if self.is_master:
            self._sync_timing()
            t0 = time.time()
            self.update_ema()
            self._sync_timing()
            ema_time += time.time() - t0

        step_log['status']['time_zero_grad'] = zero_grad_time
        step_log['status']['time_log_item'] = log_item_time
        step_log['status']['time_ema'] = ema_time
        if self.log_detail in ('timing', 'debug'):
            self._aggregate_timing_status(step_log['status'])

        return step_log

    def save_logs(self):
        filtered_logs = [
            (step, self._filter_log_for_detail(log)) for step, log in self.log
        ]

        # show with mlflow
        log_show = [l for _, l in filtered_logs if not dict_any(l, lambda x: np.isnan(x))]
        log_show = dict_reduce(log_show, lambda x: np.mean(x))
        log_show = dict_flatten(log_show, sep='/')
        if self.log_history_mode != 'none':
            if self.log_history_mode == 'steps':
                log_str = '\n'.join([
                    f'{step}: {json.dumps(dict_foreach(log, lambda x: float(x)))}'
                    for step, log in filtered_logs
                ])
            else:
                log_str = f'{self.step}: {json.dumps(dict_foreach(log_show, lambda x: float(x)))}'
            with open(os.path.join(self.output_dir, 'log.txt'), 'a') as log_file:
                log_file.write(log_str + '\n')
        for key, value in log_show.items():
            self.writer.add_scalar(key, value, self.step)
        self.writer.add_scalar('lr', self.optimizer.param_groups[0]['lr'], self.step)
        self.log = []
        
    def check_abort(self):
        """
        Check if training should be aborted due to certain conditions.
        """
        # 1. If log_scale in inflat_all mode is less than 0
        if self.mix_precision_dtype == torch.float16 and \
           self.mix_precision_mode == 'inflat_all' and \
           self.log_scale < 0:
            if self.is_master:
                print ('\n\n\033[91m')
                print (f'ABORT: log_scale in inflat_all mode is less than 0 at step {self.step}.')
                print ('This indicates that the model is diverging. You should look into the model and the data.')
                print ('\033[0m')
                self.save(non_blocking=False)
                self.save_logs()
            if self.world_size > 1:
                dist.barrier()
            raise ValueError('ABORT: log_scale in inflat_all mode is less than 0.')

    def run(self):
        """
        Run training.
        """
        if self.is_master:
            print('\nStarting training...')
        self.on_training_start()

        time_last_print = 0.0
        time_elapsed = 0.0
        while self.step < self.max_steps:
            time_start = time.time()

            step_log = self.run_step()

            time_end = time.time()
            time_elapsed += time_end - time_start

            self.step += 1

            # Print progress
            if self.is_master and self.step % self.i_print == 0:
                speed = self.i_print / (time_elapsed - time_last_print) * 3600
                columns = [
                    f'Step: {self.step}/{self.max_steps} ({self.step / self.max_steps * 100:.2f}%)',
                    f'Elapsed: {time_elapsed / 3600:.2f} h',
                    f'Speed: {speed:.2f} steps/h',
                    f'ETA: {(self.max_steps - self.step) / speed:.2f} h',
                ]
                if self.epoch_length is not None:
                    columns.insert(1, f'Epoch: {self.epoch}')
                print(' | '.join([c.ljust(25) for c in columns]), flush=True)
                time_last_print = time_elapsed

            # Check ddp
            if self.parallel_mode == 'ddp' and self.world_size > 1 and self.i_ddpcheck is not None and self.step % self.i_ddpcheck == 0:
                self.check_ddp()

            # Evaluate
            if self.step % self.i_eval == 0:
                self.evaluate()

            if self.is_master:
                self.log.append((self.step, {}))

                # Log time
                self.log[-1][1]['time'] = {
                    'step': time_end - time_start,
                    'elapsed': time_elapsed,
                }

                # Log losses
                if step_log is not None:
                    self.log[-1][1].update(step_log)

                # Log scale
                if self.mix_precision_dtype == torch.float16:
                    if self.mix_precision_mode == 'amp':
                        self.log[-1][1]['scale'] = self.scaler.get_scale()
                    elif self.mix_precision_mode == 'inflat_all':
                        self.log[-1][1]['log_scale'] = self.log_scale

                # Save log
                if self.step % self.i_log == 0:
                    self.save_logs()

                # Save checkpoint
                if self.step % self.i_save == 0:
                    self.save()
                    
            # Check abort
            self.check_abort()

        self.on_training_end()
        if self.world_size > 1:
            dist.barrier()
        if self.is_master:
            self.writer.close()
            print('Training finished.')
            
    def profile(self, wait=2, warmup=3, active=5):
        """
        Profile the training loop.
        """
        with torch.profiler.profile(
            schedule=torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=1),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(os.path.join(self.output_dir, 'profile')),
            profile_memory=True,
            with_stack=True,
        ) as prof:
            for _ in range(wait + warmup + active):
                self.run_step()
                prof.step()
