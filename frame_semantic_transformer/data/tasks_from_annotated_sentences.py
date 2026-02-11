from __future__ import annotations
from frame_semantic_transformer.data.LoaderDataCache import LoaderDataCache

from frame_semantic_transformer.data.loaders.loader import FrameAnnotatedSentence
from frame_semantic_transformer.data.tasks import (
    ArgumentsExtractionSample,
    ArgumentsExtractionTask,
    TaskSample,
    TriggerIdentificationSample,
    TriggerIdentificationTask,
    FrameClassificationSample,
    FrameClassificationTask,
    JointFrameSample,
    JointFrameTask,
)


def tasks_from_annotated_sentences(
    annotated_sentences: list[FrameAnnotatedSentence],
    loader_cache: LoaderDataCache,
    joint_mode: bool = False,
) -> list[TaskSample]:
    """
    Convert annotated sentences into training task samples.

    Args:
        annotated_sentences: List of sentences with frame annotations
        loader_cache: Cache for frame/element lookup
        joint_mode: If True, generate JointFrameSamples for end-to-end training.
                   If False (default), generate separate samples for the 3-task
                   cascade (trigger ID, frame classification, argument extraction).

    Returns:
        List of TaskSample objects for training
    """
    if joint_mode:
        return _tasks_from_annotated_sentences_joint(annotated_sentences, loader_cache)
    else:
        return _tasks_from_annotated_sentences_cascade(annotated_sentences, loader_cache)


def _tasks_from_annotated_sentences_cascade(
    annotated_sentences: list[FrameAnnotatedSentence],
    loader_cache: LoaderDataCache,
) -> list[TaskSample]:
    """Generate samples for the 3-task cascade approach (original behavior)."""
    task_samples: list[TaskSample] = []
    for annotated_sentence in annotated_sentences:
        trigger_locs = []
        for annotation in annotated_sentence.annotations:
            for trigger_loc in annotation.trigger_locs:
                trigger_locs.append(trigger_loc)
                task_samples.append(
                    FrameClassificationSample(
                        task=FrameClassificationTask(
                            text=annotated_sentence.text,
                            trigger_loc=trigger_loc,
                            loader_cache=loader_cache,
                        ),
                        frame=annotation.frame,
                    )
                )
                task_samples.append(
                    ArgumentsExtractionSample(
                        task=ArgumentsExtractionTask(
                            text=annotated_sentence.text,
                            trigger_loc=trigger_loc,
                            frame=annotation.frame,
                            loader_cache=loader_cache,
                        ),
                        frame_elements=annotation.frame_elements,
                    )
                )
        if not annotated_sentence.skip_trigger_identification_task:
            task_samples.append(
                TriggerIdentificationSample(
                    task=TriggerIdentificationTask(text=annotated_sentence.text),
                    trigger_locs=trigger_locs,
                )
            )
    return task_samples


def _tasks_from_annotated_sentences_joint(
    annotated_sentences: list[FrameAnnotatedSentence],
    loader_cache: LoaderDataCache,
) -> list[TaskSample]:
    """Generate samples for end-to-end joint frame parsing."""
    task_samples: list[TaskSample] = []

    for annotated_sentence in annotated_sentences:
        # Skip sentences without annotations
        if not annotated_sentence.annotations:
            continue

        task_samples.append(
            JointFrameSample(
                task=JointFrameTask(text=annotated_sentence.text),
                annotations=annotated_sentence.annotations,
            )
        )

    return task_samples
