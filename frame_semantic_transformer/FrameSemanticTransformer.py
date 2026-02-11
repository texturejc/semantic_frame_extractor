from __future__ import annotations

import logging
from textwrap import dedent
from pprint import pformat
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple, cast
import torch
from transformers import T5ForConditionalGeneration, T5TokenizerFast

from frame_semantic_transformer.constants import (
    MODEL_MAX_LENGTH,
    MODEL_REVISION,
    OFFICIAL_RELEASES,
)
from frame_semantic_transformer.data.LoaderDataCache import LoaderDataCache
from frame_semantic_transformer.data.data_utils import chunk_list, marked_string_to_locs
from frame_semantic_transformer.data.loaders.loader import InferenceLoader
from frame_semantic_transformer.data.loaders.framenet17 import Framenet17InferenceLoader
from frame_semantic_transformer.predict import batch_predict
from frame_semantic_transformer.data.tasks import (
    ArgumentsExtractionTask,
    FrameClassificationTask,
    JointFrameTask,
    Task,
    TriggerIdentificationTask,
)

# has the form {sentence: {trigger_loc: (frame, {frame_element: text})}}
ResultsAccumulator = Dict[str, Dict[int, Tuple[str, Dict[str, str]]]]


@dataclass
class FrameElementResult:
    name: str
    text: str


@dataclass
class FrameResult:
    name: str
    trigger_location: int
    frame_elements: list[FrameElementResult]


@dataclass
class DetectFramesResult:
    sentence: str
    trigger_locations: list[int]
    frames: list[FrameResult]


class FrameSemanticTransformer:
    _model: T5ForConditionalGeneration | None = None
    _tokenizer: T5TokenizerFast | None = None
    model_path: str
    model_revision: str | None = None
    device: torch.device
    batch_size: int
    predictions_per_sample: int
    loader_cache: LoaderDataCache

    def __init__(
        self,
        model_name_or_path: str = "base",
        use_gpu: bool | int = torch.cuda.is_available(),
        batch_size: int = 8,
        predictions_per_sample: int = 5,
        inference_loader: Optional[InferenceLoader] = None,
        logging_level: int = logging.WARNING,
    ):
        caller_supplied_logging_level = logging_level
        if logging_level not in logging._levelToName:
            logging_level = logging.WARNING

        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging_level)

        if logging_level != caller_supplied_logging_level:
            self.logger.warning(
                dedent(
                    """\
                    caller passed logging_level={0}
                    which is not a legal logging level;
                    the default level of {1} (i.e., {2})
                    will be used"""
                )
                .replace("\n", " ")
                .format(
                    pformat(caller_supplied_logging_level),
                    logging_level,
                    logging.getLevelName(logging_level),
                )
            )

        self.model_path = model_name_or_path
        if model_name_or_path in OFFICIAL_RELEASES:
            self.model_path = f"chanind/frame-semantic-transformer-{model_name_or_path}"
            self.model_revision = MODEL_REVISION

        # bool is a subtype of int, so isinstance(False, int) returns True
        if (
            isinstance(use_gpu, int)
            and not isinstance(use_gpu, bool)
            and use_gpu in range(torch.cuda.device_count())
        ):
            self.device = torch.device(f"cuda:{use_gpu}")
        elif isinstance(use_gpu, bool) and use_gpu and torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif isinstance(use_gpu, bool) and not use_gpu:
            self.device = torch.device("cpu")
        else:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
                device_description = "the first available GPU"
            else:
                self.device = torch.device("cpu")
                device_description = "the CPU"
            self.logger.warning(
                dedent(
                    """\
                    caller passed use_gpu={0} but a bool
                    or the int index of an available GPU
                    was expected; defaulting to {1}"""
                )
                .replace("\n", " ")
                .format(pformat(use_gpu), device_description)
            )

        self.batch_size = batch_size
        self.predictions_per_sample = predictions_per_sample
        loader = inference_loader or Framenet17InferenceLoader()
        self.loader_cache = LoaderDataCache(loader)

    def setup(self) -> None:
        """
        Initialize the model and tokenizer, and download models / files as needed
        If this is not called explicitly it will be lazily called before inference
        """
        self._model = T5ForConditionalGeneration.from_pretrained(
            self.model_path, revision=self.model_revision
        ).to(self.device)
        self._tokenizer = T5TokenizerFast.from_pretrained(
            self.model_path,
            revision=self.model_revision,
            model_max_length=MODEL_MAX_LENGTH,
            legacy=False,
        )
        self.loader_cache.setup()
        self._validate_loader()

    def _validate_loader(self) -> None:
        """
        Helper to ensure that the loader being used matches the one used to train the model
        otherwise results will be potentially nonsensical
        """
        loader = self.loader_cache.loader
        config = self.model.config
        expected_loader_name = (
            config.inference_loader
            if hasattr(config, "inference_loader")
            else loader.name()
        )
        if expected_loader_name != loader.name():
            raise ValueError(
                f"Model {self.model_path} was trained with inference loader {expected_loader_name} "
                f"but you are using {loader.name()}. Please pass in the correct loader as 'inference_loader' "
                f"when initializing FrameSemanticTransfomer."
            )

    @property
    def model(self) -> T5ForConditionalGeneration:
        if not self._model:
            self.setup()
        return cast(T5ForConditionalGeneration, self._model)

    @property
    def tokenizer(self) -> T5TokenizerFast:
        if not self._tokenizer:
            self.setup()
        return cast(T5TokenizerFast, self._tokenizer)

    def _batch_predict(self, inputs: list[str]) -> list[str]:
        """
        helper to avoid needing to repeatedly pass in the same params every call to predict
        """
        return batch_predict(
            self.model,
            self.tokenizer,
            inputs,
            num_beams=self.predictions_per_sample,
            num_return_sequences=self.predictions_per_sample,
        )

    def detect_frames(self, sentence: str) -> DetectFramesResult:
        return self.detect_frames_bulk([sentence])[0]

    def _collate_results(
        self, results_acc: ResultsAccumulator
    ) -> dict[str, DetectFramesResult]:
        """
        helper to turn the results accumulator into DetectFramesResults
        """
        results: dict[str, DetectFramesResult] = {}
        for sentence, frame_data in results_acc.items():
            frame_results: list[FrameResult] = []
            for trigger_loc, (frame, elements) in frame_data.items():
                frame_results.append(
                    FrameResult(
                        name=frame,
                        trigger_location=trigger_loc,
                        frame_elements=[
                            FrameElementResult(element, text)
                            for element, text in elements.items()
                        ],
                    )
                )
            results[sentence] = DetectFramesResult(
                sentence,
                trigger_locations=list(frame_data.keys()),
                frames=frame_results,
            )
        return results

    def detect_frames_bulk(self, sentences: Iterable[str]) -> list[DetectFramesResult]:
        tasks_queue: list[Task] = []
        # slowly build up results from each task as they complete
        results_acc: ResultsAccumulator = defaultdict(dict)
        for sentence in sentences:
            tasks_queue.append(TriggerIdentificationTask(text=sentence))
        while len(tasks_queue) > 0:
            batch = tasks_queue[: self.batch_size]
            tasks_queue = tasks_queue[self.batch_size :]
            batch_results = self._batch_predict([task.get_input() for task in batch])
            for task, preds in zip(
                batch, chunk_list(batch_results, self.predictions_per_sample)
            ):
                if isinstance(task, TriggerIdentificationTask):
                    # first identify triggers
                    text_with_triggers_marked = task.parse_output(
                        preds, self.loader_cache
                    )
                    trigger_locs = marked_string_to_locs(
                        task.text, text_with_triggers_marked
                    )
                    for trigger_loc in trigger_locs:
                        tasks_queue.append(
                            FrameClassificationTask(
                                text=task.text,
                                trigger_loc=trigger_loc,
                                loader_cache=self.loader_cache,
                            )
                        )
                elif isinstance(task, FrameClassificationTask):
                    # then identify frames
                    frame = task.parse_output(preds, self.loader_cache)
                    if frame:
                        results_acc[task.text][task.trigger_loc] = (frame, {})
                        tasks_queue.append(
                            ArgumentsExtractionTask(
                                text=task.text,
                                trigger_loc=task.trigger_loc,
                                frame=frame,
                                loader_cache=self.loader_cache,
                            )
                        )
                elif isinstance(task, ArgumentsExtractionTask):
                    # finally identify frame elements
                    frame_element_tuples = task.parse_output(preds, self.loader_cache)
                    results_acc[task.text][task.trigger_loc][1].update(
                        frame_element_tuples
                    )
        results_map = self._collate_results(results_acc)
        results = []
        for sentence in sentences:
            if sentence in results_map:
                results.append(results_map[sentence])
            else:
                results.append(
                    DetectFramesResult(sentence, trigger_locations=[], frames=[])
                )
        return results

    def detect_frames_joint(self, sentence: str) -> DetectFramesResult:
        """
        Detect frames using end-to-end joint model (single-pass inference).

        This method uses a model trained with joint_mode=True that predicts
        all frames, triggers, and arguments in a single forward pass.

        Args:
            sentence: The input sentence to analyze

        Returns:
            DetectFramesResult containing detected frames and their arguments
        """
        return self.detect_frames_joint_bulk([sentence])[0]

    def detect_frames_joint_bulk(
        self, sentences: Iterable[str]
    ) -> list[DetectFramesResult]:
        """
        Detect frames for multiple sentences using end-to-end joint model.

        This method uses a model trained with joint_mode=True that predicts
        all frames, triggers, and arguments in a single forward pass, eliminating
        the cascade of three separate predictions.

        Args:
            sentences: Iterable of input sentences to analyze

        Returns:
            List of DetectFramesResult, one per input sentence
        """
        sentences_list = list(sentences)
        results: list[DetectFramesResult] = []

        # Process in batches
        for batch_start in range(0, len(sentences_list), self.batch_size):
            batch = sentences_list[batch_start : batch_start + self.batch_size]

            # Create joint tasks for each sentence
            tasks = [JointFrameTask(text=sent) for sent in batch]
            inputs = [task.get_input() for task in tasks]

            # Get predictions
            batch_results = self._batch_predict(inputs)

            # Parse each result
            for task, preds in zip(
                tasks, chunk_list(batch_results, self.predictions_per_sample)
            ):
                parsed_frames = JointFrameTask.parse_output(preds, self.loader_cache)
                result = self._convert_joint_to_result(task.text, parsed_frames)
                results.append(result)

        return results

    def _convert_joint_to_result(
        self, sentence: str, parsed_frames: list
    ) -> DetectFramesResult:
        """
        Convert parsed joint frames to DetectFramesResult format.

        Args:
            sentence: Original sentence
            parsed_frames: List of ParsedFrame from JointFrameTask.parse_output

        Returns:
            DetectFramesResult with frames and trigger locations
        """
        frame_results: list[FrameResult] = []
        trigger_locations: list[int] = []

        for parsed_frame in parsed_frames:
            # Find trigger location in sentence
            trigger_loc = self._find_trigger_location(
                sentence, parsed_frame.trigger_text
            )
            if trigger_loc >= 0:
                trigger_locations.append(trigger_loc)

            # Convert frame elements
            frame_elements = [
                FrameElementResult(name=elem_name, text=elem_text)
                for elem_name, elem_text in parsed_frame.frame_elements
            ]

            frame_results.append(
                FrameResult(
                    name=parsed_frame.frame_name,
                    trigger_location=trigger_loc,
                    frame_elements=frame_elements,
                )
            )

        return DetectFramesResult(
            sentence=sentence,
            trigger_locations=trigger_locations,
            frames=frame_results,
        )

    def _find_trigger_location(self, sentence: str, trigger_text: str) -> int:
        """
        Find the character index of a trigger word in a sentence.

        Args:
            sentence: The full sentence
            trigger_text: The trigger word/phrase to find

        Returns:
            Character index of the trigger, or -1 if not found
        """
        if not trigger_text:
            return -1

        # Try exact match first
        idx = sentence.find(trigger_text)
        if idx >= 0:
            return idx

        # Try case-insensitive match
        idx = sentence.lower().find(trigger_text.lower())
        if idx >= 0:
            return idx

        return -1
