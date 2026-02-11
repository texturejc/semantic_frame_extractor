from __future__ import annotations
import logging
from typing import Literal, Optional, Union
import pytorch_lightning as pl
import torch
from transformers import T5ForConditionalGeneration, T5TokenizerFast
from pytorch_lightning.loggers import Logger
from pytorch_lightning.callbacks import (
    Callback,
    ModelCheckpoint,
    EarlyStopping,
    TQDMProgressBar,
)
from frame_semantic_transformer.constants import (
    DEFAULT_NUM_WORKERS,
    MODEL_MAX_LENGTH,
    DEFAULT_BASE_MODEL,
)
from frame_semantic_transformer.data.LoaderDataCache import LoaderDataCache

from frame_semantic_transformer.data.TaskSampleDataset import TaskSampleDataset
from frame_semantic_transformer.data.loaders.framenet17 import (
    Framenet17InferenceLoader,
    Framenet17TrainingLoader,
)
from frame_semantic_transformer.data.loaders.loader import (
    InferenceLoader,
    TrainingLoader,
)
from frame_semantic_transformer.data.tasks_from_annotated_sentences import (
    tasks_from_annotated_sentences,
)
from frame_semantic_transformer.training.TrainingDataModule import TrainDataModule
from frame_semantic_transformer.training.TrainingModelWrapper import (
    TrainingModelWrapper,
    LRSchedulerType,
)

logger = logging.getLogger(__name__)


# Special tokens for joint frame parsing
JOINT_MODEL_SPECIAL_TOKENS = [
    "<trig>",
    "</trig>",
    "PARSE",
    "FRAME",
]


def train(
    base_model: str = DEFAULT_BASE_MODEL,
    batch_size: int = 8,
    max_epochs: int = 10,
    use_gpu: bool = torch.cuda.is_available(),
    output_dir: str = "outputs",
    early_stopping_patience_epochs: int = 0,  # 0 to disable early stopping feature
    precision: Union[
        Literal[64, 32, 16], Literal["64", "32", "16", "bf16", "16-mixed", "bf16-mixed"]
    ] = 32,
    lr: float = 1e-4,
    lr_gamma: float = 1.0,
    lr_scheduler: LRSchedulerType = "cosine_warmup",
    warmup_ratio: float = 0.1,
    accumulate_grad_batches: int = 1,
    num_workers: int = DEFAULT_NUM_WORKERS,
    save_only_last_epoch: bool = False,
    balance_tasks: bool = True,
    max_task_duplication_factor: int = 2,
    skip_initial_epochs_validation: int = 0,
    inference_loader: Optional[InferenceLoader] = None,
    training_loader: Optional[TrainingLoader] = None,
    pl_callbacks: Optional[list[Callback]] = None,
    pl_loggers: Optional[list[Logger]] = None,
    resume_from_checkpoint: Optional[str] = None,
    remove_non_optimal_models: bool = True,
    joint_model: bool = False,
) -> tuple[T5ForConditionalGeneration, T5TokenizerFast]:
    device = torch.device("cuda" if use_gpu else "cpu")
    logger.info(f"loading base model: {base_model}")
    model = T5ForConditionalGeneration.from_pretrained(base_model).to(device)
    tokenizer = T5TokenizerFast.from_pretrained(
        base_model, model_max_length=MODEL_MAX_LENGTH
    )

    # Add special tokens for joint model
    if joint_model:
        logger.info("adding special tokens for joint model")
        num_added = tokenizer.add_special_tokens(
            {"additional_special_tokens": JOINT_MODEL_SPECIAL_TOKENS}
        )
        if num_added > 0:
            model.resize_token_embeddings(len(tokenizer))
            logger.info(f"added {num_added} special tokens, resized embeddings")

    if not inference_loader:
        inference_loader = Framenet17InferenceLoader()
    loader_cache = LoaderDataCache(inference_loader)
    if not training_loader:
        training_loader = Framenet17TrainingLoader()

    model.config.training_loader = training_loader.name()
    model.config.inference_loader = inference_loader.name()
    model.config.joint_model = joint_model

    inference_loader.setup()
    training_loader.setup()

    logger.info("loading train/test/val datasets")
    training_data = training_loader.load_training_data()
    validation_data = training_loader.load_validation_data()
    test_data = training_loader.load_test_data()

    train_dataset = TaskSampleDataset(
        tasks_from_annotated_sentences(
            training_data, loader_cache, joint_mode=joint_model
        ),
        tokenizer,
        balance_tasks=balance_tasks if not joint_model else False,
        max_task_duplication_factor=max_task_duplication_factor,
        augmentations=training_loader.get_augmentations(),
    )
    val_dataset = TaskSampleDataset(
        tasks_from_annotated_sentences(
            validation_data, loader_cache, joint_mode=joint_model
        ),
        tokenizer,
        balance_tasks=False,
    )
    test_dataset = TaskSampleDataset(
        tasks_from_annotated_sentences(test_data, loader_cache, joint_mode=joint_model),
        tokenizer,
        balance_tasks=False,
    )

    data_module = TrainDataModule(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    model_wrapper = TrainingModelWrapper(
        model,
        tokenizer,
        lr=lr,
        lr_gamma=lr_gamma,
        lr_scheduler_type=lr_scheduler,
        warmup_ratio=warmup_ratio,
        output_dir=output_dir,
        save_only_last_epoch=save_only_last_epoch,
        skip_initial_epochs_validation=skip_initial_epochs_validation,
        loader_cache=loader_cache,
        remove_non_optimal_models=remove_non_optimal_models,
    )

    # add callbacks
    callbacks: list[Callback] = [TQDMProgressBar(refresh_rate=5)]
    if pl_callbacks:
        callbacks.extend(pl_callbacks)

    if early_stopping_patience_epochs > 0:
        early_stop_callback = EarlyStopping(
            monitor="val_loss",
            min_delta=0.00,
            patience=early_stopping_patience_epochs,
            verbose=True,
            mode="min",
        )
        callbacks.append(early_stop_callback)

    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        dirpath=output_dir,
        filename="best-checkpoint",
        save_top_k=1,
        mode="min",
    )
    callbacks.append(checkpoint_callback)

    # prepare trainer
    trainer = pl.Trainer(
        callbacks=callbacks,
        max_epochs=max_epochs,
        accelerator="gpu" if use_gpu else "cpu",
        devices=1 if use_gpu else "auto",
        precision=precision,
        accumulate_grad_batches=accumulate_grad_batches,
        log_every_n_steps=1,
        logger=pl_loggers or True,
    )

    logger.info("beginning training")

    # fit trainer (ckpt_path is the PL 2.x way to resume from checkpoint)
    trainer.fit(model_wrapper, data_module, ckpt_path=resume_from_checkpoint)

    return model, tokenizer
