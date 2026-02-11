from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence

from frame_semantic_transformer.data.LoaderDataCache import LoaderDataCache
from frame_semantic_transformer.data.frame_types import (
    FrameAnnotation,
    FrameElementAnnotation,
)

from .TaskSample import TaskSample
from .JointFrameTask import (
    JointFrameTask,
    ParsedFrame,
    format_joint_output,
    format_multiple_frames,
)


@dataclass
class JointFrameSample(TaskSample):
    """
    Training sample for joint end-to-end frame parsing.

    Generates a single prediction that includes all frames in a sentence with their
    triggers and frame elements.
    """

    task: JointFrameTask
    annotations: list[FrameAnnotation]

    def get_target(self) -> str:
        """
        Generate the target output string in unified format.

        Output format: "FRAME {name} <trig>{trigger}</trig> | {Element}={text} | ..."
        Multiple frames separated by " || "
        """
        frames_data: list[tuple[str, str, list[tuple[str, str]]]] = []

        for annotation in self.annotations:
            frame_name = annotation.frame

            # Get trigger text from the first trigger location
            if annotation.trigger_locs:
                # Find the word at the trigger location
                trigger_loc = annotation.trigger_locs[0]
                trigger_text = self._extract_trigger_word(trigger_loc)
            else:
                trigger_text = ""

            # Get frame elements as (name, text) tuples
            frame_elements = [
                (fe.name, self.task.text[fe.start_loc : fe.end_loc])
                for fe in annotation.frame_elements
            ]

            frames_data.append((frame_name, trigger_text, frame_elements))

        if len(frames_data) == 1:
            frame_name, trigger_text, frame_elements = frames_data[0]
            return format_joint_output(frame_name, trigger_text, frame_elements)
        else:
            return format_multiple_frames(frames_data)

    def _extract_trigger_word(self, trigger_loc: int) -> str:
        """
        Extract the trigger word starting at the given location.
        Finds the word boundary after the trigger location.
        """
        text = self.task.text

        # Find the end of the word (next whitespace or end of string)
        end_loc = trigger_loc
        while end_loc < len(text) and not text[end_loc].isspace():
            end_loc += 1

        return text[trigger_loc:end_loc]

    @staticmethod
    def evaluate_prediction(
        prediction_outputs: Sequence[str],
        target: str,
        input_str: str,
        loader_cache: LoaderDataCache,
    ) -> tuple[float, float, float]:
        """
        Evaluate joint prediction against target.

        Returns (true_pos, false_pos, false_neg) scores.
        Evaluates:
        - Frame identification (1.0 per correct frame)
        - Trigger identification (0.5 per correct trigger per frame)
        - Frame elements (1.0 for core elements, 0.5 for non-core)
        """
        # Parse prediction and target
        predicted_frames = JointFrameTask.parse_output(prediction_outputs, loader_cache)
        target_frames = JointFrameTask.parse_output([target], loader_cache)

        true_pos = 0.0
        false_pos = 0.0
        false_neg = 0.0

        # Create lookup for target frames by frame name + trigger
        target_lookup: dict[tuple[str, str], ParsedFrame] = {}
        for frame in target_frames:
            key = (frame.frame_name, frame.trigger_text.lower())
            target_lookup[key] = frame

        pred_lookup: dict[tuple[str, str], ParsedFrame] = {}
        for frame in predicted_frames:
            key = (frame.frame_name, frame.trigger_text.lower())
            pred_lookup[key] = frame

        # Evaluate frame-level matches
        matched_targets: set[tuple[str, str]] = set()

        for pred_key, pred_frame in pred_lookup.items():
            if pred_key in target_lookup:
                # Frame and trigger match - count as true positive for frame
                true_pos += 1.0
                matched_targets.add(pred_key)

                target_frame = target_lookup[pred_key]

                # Evaluate frame elements
                tp, fp, fn = _evaluate_frame_elements(
                    pred_frame, target_frame, loader_cache
                )
                true_pos += tp
                false_pos += fp
                false_neg += fn
            else:
                # Predicted frame not in targets - false positive
                # Count frame + all its elements as false positives
                false_pos += 1.0
                for element_name, _ in pred_frame.frame_elements:
                    score = _get_element_score(
                        pred_frame.frame_name, element_name, loader_cache
                    )
                    false_pos += score

        # Count unmatched target frames as false negatives
        for target_key, target_frame in target_lookup.items():
            if target_key not in matched_targets:
                false_neg += 1.0
                # Count all target frame elements as false negatives
                for element_name, _ in target_frame.frame_elements:
                    score = _get_element_score(
                        target_frame.frame_name, element_name, loader_cache
                    )
                    false_neg += score

        return (true_pos, false_pos, false_neg)


def _evaluate_frame_elements(
    pred_frame: ParsedFrame,
    target_frame: ParsedFrame,
    loader_cache: LoaderDataCache,
) -> tuple[float, float, float]:
    """
    Evaluate frame element predictions for a matched frame.

    Returns (true_pos, false_pos, false_neg).
    """
    true_pos = 0.0
    false_pos = 0.0
    false_neg = 0.0

    # Convert to sets for comparison (element_name, normalized_text)
    pred_elements = {
        (name, text.lower().strip()) for name, text in pred_frame.frame_elements
    }
    target_elements = {
        (name, text.lower().strip()) for name, text in target_frame.frame_elements
    }

    frame_name = pred_frame.frame_name

    for element in pred_elements:
        element_name = element[0]
        score = _get_element_score(frame_name, element_name, loader_cache)
        if element in target_elements:
            true_pos += score
        else:
            false_pos += score

    for element in target_elements:
        element_name = element[0]
        if element not in pred_elements:
            score = _get_element_score(frame_name, element_name, loader_cache)
            false_neg += score

    return (true_pos, false_pos, false_neg)


def _get_element_score(
    frame_name: str, element_name: str, loader_cache: LoaderDataCache
) -> float:
    """
    Get evaluation score weight for a frame element.
    Core elements are weighted 1.0, non-core elements are weighted 0.5.
    """
    try:
        frame = loader_cache.get_frame(frame_name)
        if element_name in frame.non_core_elements:
            return 0.5
    except Exception:
        pass
    return 1.0
