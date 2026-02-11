from __future__ import annotations
from dataclasses import dataclass
import re
from typing import Sequence, NamedTuple

from transformers import T5TokenizerFast

from frame_semantic_transformer.data.LoaderDataCache import LoaderDataCache

from .Task import Task


class ParsedFrame(NamedTuple):
    """Parsed result from joint frame prediction output"""

    frame_name: str
    trigger_text: str
    frame_elements: list[tuple[str, str]]  # [(element_name, text), ...]


@dataclass
class JointFrameTask(Task):
    """
    End-to-end joint frame parsing task.

    Input format: "PARSE: {sentence}"
    Output format: "FRAME {name} <trig>{trigger}</trig> | {Element}={text} | ..."

    For multiple frames, outputs are separated by "||":
    "FRAME Frame1 <trig>word1</trig> | Arg=val || FRAME Frame2 <trig>word2</trig> | Arg=val"
    """

    text: str

    @staticmethod
    def get_task_name() -> str:
        return "joint_frame"

    def get_input(self) -> str:
        return f"PARSE: {self.text}"

    @staticmethod
    def parse_output(
        prediction_outputs: Sequence[str], loader_cache: LoaderDataCache
    ) -> list[ParsedFrame]:
        """
        Parse the joint frame output format back into structured data.

        Expected format: "FRAME {name} <trig>{trigger}</trig> | {Element}={text} | ..."
        Multiple frames separated by "||"
        """
        output = prediction_outputs[0]
        frames: list[ParsedFrame] = []

        # Split by || for multiple frames
        frame_strs = output.split("||")

        for frame_str in frame_strs:
            frame_str = frame_str.strip()
            if not frame_str:
                continue

            parsed = _parse_single_frame(frame_str, loader_cache)
            if parsed:
                frames.append(parsed)

        return frames


def _parse_single_frame(
    frame_str: str, loader_cache: LoaderDataCache
) -> ParsedFrame | None:
    """
    Parse a single frame output string.

    Expected format: "FRAME {name} <trig>{trigger}</trig> | {Element}={text} | ..."
    """
    frame_str = T5TokenizerFast.clean_up_tokenization(frame_str)

    # Extract frame name: "FRAME FrameName ..."
    frame_match = re.match(r"FRAME\s+(\S+)", frame_str)
    if not frame_match:
        return None

    raw_frame_name = frame_match.group(1)

    # Validate/standardize frame name
    frame_name = loader_cache.standardize_frame_name(raw_frame_name)
    if frame_name is None:
        return None

    # Extract trigger text: "<trig>...</trig>"
    trigger_match = re.search(r"<trig>(.*?)</trig>", frame_str)
    trigger_text = trigger_match.group(1).strip() if trigger_match else ""

    # Extract frame elements after the trigger marker
    # Format: "| Element = text | Element2 = text2"
    frame_elements: list[tuple[str, str]] = []

    # Find everything after </trig>
    trig_end = frame_str.find("</trig>")
    if trig_end != -1:
        elements_str = frame_str[trig_end + 7 :]  # len("</trig>") = 7
    else:
        # Try to extract elements after frame name
        elements_str = re.sub(r"^FRAME\s+\S+\s*", "", frame_str)

    # Split by | and parse each element
    for element_span in elements_str.split("|"):
        element_span = element_span.strip()
        if not element_span or "=" not in element_span:
            continue

        parts = element_span.split("=", 1)
        if len(parts) != 2:
            continue

        raw_element_name = parts[0].strip()
        element_text = parts[1].strip()

        # Validate/standardize element name
        fixed_element = loader_cache.standardize_element_name(raw_element_name)
        if fixed_element is not None and element_text:
            frame_elements.append((fixed_element, element_text))

    return ParsedFrame(
        frame_name=frame_name, trigger_text=trigger_text, frame_elements=frame_elements
    )


def format_joint_output(
    frame_name: str,
    trigger_text: str,
    frame_elements: list[tuple[str, str]],
) -> str:
    """
    Format a single frame as joint output string.

    Output format: "FRAME {name} <trig>{trigger}</trig> | {Element}={text} | ..."
    """
    parts = [f"FRAME {frame_name} <trig>{trigger_text}</trig>"]

    for element_name, element_text in frame_elements:
        parts.append(f"{element_name} = {element_text}")

    return " | ".join(parts)


def format_multiple_frames(
    frames: list[tuple[str, str, list[tuple[str, str]]]]
) -> str:
    """
    Format multiple frames as joint output string.

    Args:
        frames: List of (frame_name, trigger_text, frame_elements) tuples

    Output format: Multiple frame strings separated by " || "
    """
    frame_strs = [
        format_joint_output(frame_name, trigger_text, frame_elements)
        for frame_name, trigger_text, frame_elements in frames
    ]
    return " || ".join(frame_strs)
