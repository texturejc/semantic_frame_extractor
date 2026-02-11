# Frame Semantic Transformer - Usage Guide

A state-of-the-art frame semantic parser using T5/Flan-T5 models. Identifies frames, triggers, and frame elements in text.

## Table of Contents

- [Quick Start](#quick-start)
- [Installation](#installation)
- [Inference](#inference)
- [Training](#training)
- [Training on Google Colab](#training-on-google-colab)
- [Configuration Options](#configuration-options)
- [Output Format](#output-format)

---

## Quick Start

```python
from frame_semantic_transformer import FrameSemanticTransformer

# Load pre-trained model
parser = FrameSemanticTransformer("base")

# Parse a sentence
result = parser.detect_frames("I'm getting quite hungry.")

# View results
for frame in result.frames:
    print(f"Frame: {frame.name}")
    print(f"Trigger at position: {frame.trigger_location}")
    for element in frame.frame_elements:
        print(f"  {element.name}: {element.text}")
```

**Output:**
```
Frame: Becoming_aware
Trigger at position: 4
  Cognizer: I
  Phenomenon: hungry
```

---

## Installation

```bash
pip install frame-semantic-transformer
```

Or install from source:
```bash
git clone https://github.com/chanind/frame-semantic-transformer
cd frame-semantic-transformer
pip install -e .
```

---

## Inference

### Using Pre-trained Models

```python
from frame_semantic_transformer import FrameSemanticTransformer

# Option 1: Use official releases ("base" or "small")
parser = FrameSemanticTransformer("base")

# Option 2: Use a custom trained model
parser = FrameSemanticTransformer("/path/to/your/model")

# Option 3: Use a HuggingFace model
parser = FrameSemanticTransformer("your-username/your-model")
```

### Single Sentence

```python
result = parser.detect_frames("The dog chased the cat across the yard.")

print(f"Sentence: {result.sentence}")
print(f"Trigger locations: {result.trigger_locations}")

for frame in result.frames:
    print(f"\nFrame: {frame.name}")
    print(f"  Trigger position: {frame.trigger_location}")
    for elem in frame.frame_elements:
        print(f"  {elem.name} = '{elem.text}'")
```

### Multiple Sentences (Batch Processing)

```python
sentences = [
    "She bought a new car yesterday.",
    "The children are playing in the park.",
    "He decided to quit his job."
]

results = parser.detect_frames_bulk(sentences)

for result in results:
    print(f"\n--- {result.sentence} ---")
    for frame in result.frames:
        print(f"  {frame.name}: {[e.name for e in frame.frame_elements]}")
```

### GPU Usage

```python
# Auto-detect GPU
parser = FrameSemanticTransformer("base", use_gpu=True)

# Use specific GPU
parser = FrameSemanticTransformer("base", use_gpu=0)  # GPU 0

# Force CPU
parser = FrameSemanticTransformer("base", use_gpu=False)
```

### Adjusting Batch Size and Beam Search

```python
parser = FrameSemanticTransformer(
    "base",
    batch_size=16,              # Process 16 samples at once
    predictions_per_sample=5,   # Beam search width
)
```

---

## Training

### Basic Training (Cascade Model)

The default approach uses a 3-task cascade: Trigger ID → Frame Classification → Argument Extraction.

```python
from frame_semantic_transformer.training import train

model, tokenizer = train(
    base_model="google/flan-t5-base",  # Recommended backbone
    batch_size=8,
    max_epochs=10,
    output_dir="./my_model",
)
```

### Training with Modern Features

```python
from frame_semantic_transformer.training import train

model, tokenizer = train(
    # Model
    base_model="google/flan-t5-base",

    # Training
    batch_size=8,
    max_epochs=10,
    lr=1e-4,

    # Modern LR schedule (warmup + cosine decay)
    lr_scheduler="cosine_warmup",  # or "one_cycle", "exponential"
    warmup_ratio=0.1,              # 10% warmup

    # Larger effective batch via gradient accumulation
    accumulate_grad_batches=4,     # effective batch = 8 * 4 = 32

    # Mixed precision for faster training
    precision="16-mixed",

    # Output
    output_dir="./my_model",
)
```

### Joint Model Training (End-to-End)

The joint model predicts all frames in a single pass, eliminating cascade errors.

```python
from frame_semantic_transformer.training import train

model, tokenizer = train(
    base_model="google/flan-t5-base",
    joint_model=True,  # Enable end-to-end joint training
    batch_size=8,
    max_epochs=15,
    lr_scheduler="cosine_warmup",
    output_dir="./my_joint_model",
)
```

### Using a Joint Model for Inference

```python
from frame_semantic_transformer import FrameSemanticTransformer

parser = FrameSemanticTransformer("/path/to/joint_model")

# Use joint inference (single pass)
result = parser.detect_frames_joint("The dog chased the cat.")

# Or batch processing
results = parser.detect_frames_joint_bulk(sentences)
```

### Custom Data Loaders

```python
from frame_semantic_transformer.training import train
from frame_semantic_transformer.data.loaders import InferenceLoader, TrainingLoader

class MyTrainingLoader(TrainingLoader):
    def load_training_data(self):
        # Return list of FrameAnnotatedSentence
        ...

    def load_validation_data(self):
        ...

    def load_test_data(self):
        ...

model, tokenizer = train(
    training_loader=MyTrainingLoader(),
    inference_loader=MyInferenceLoader(),
    ...
)
```

### Resume Training from Checkpoint

```python
model, tokenizer = train(
    base_model="google/flan-t5-base",
    resume_from_checkpoint="./my_model/best-checkpoint.ckpt",
    max_epochs=20,
    output_dir="./my_model",
)
```

---

## Training on Google Colab

Google Colab provides free GPU access, making it an excellent option for training. The training data (FrameNet 1.7) downloads automatically.

### Complete Colab Notebook

```python
# =============================================================================
# Cell 1: Install dependencies
# =============================================================================
!pip install frame-semantic-transformer

# =============================================================================
# Cell 2: Download training data (FrameNet 1.7 via NLTK)
# =============================================================================
import nltk
nltk.download('framenet_v17')

# =============================================================================
# Cell 3: Train the model
# =============================================================================
from frame_semantic_transformer.training import train

model, tokenizer = train(
    # Model - Flan-T5 is recommended
    base_model="google/flan-t5-base",

    # Training settings optimized for Colab T4 GPU
    batch_size=8,
    max_epochs=10,
    lr=1e-4,
    lr_scheduler="cosine_warmup",
    warmup_ratio=0.1,

    # Mixed precision - faster and uses less memory
    precision="16-mixed",

    # Output directory
    output_dir="/content/my_model",
)

# =============================================================================
# Cell 4: Test the trained model
# =============================================================================
from frame_semantic_transformer import FrameSemanticTransformer

parser = FrameSemanticTransformer("/content/my_model")
result = parser.detect_frames("She bought a new car yesterday.")

for frame in result.frames:
    print(f"Frame: {frame.name}")
    for elem in frame.frame_elements:
        print(f"  {elem.name}: {elem.text}")

# =============================================================================
# Cell 5: Save to Google Drive (optional)
# =============================================================================
from google.colab import drive
drive.mount('/content/drive')
!cp -r /content/my_model /content/drive/MyDrive/frame_semantic_model
```

### Colab Settings

| Setting | Recommendation |
|---------|----------------|
| Runtime type | GPU (T4 is free tier) |
| Batch size | 8 (T4 has 15GB VRAM) |
| Precision | `"16-mixed"` (saves memory, faster) |
| Epochs | 10-15 for good results |
| Training time | ~2-4 hours on T4 |

### Training with Joint Model on Colab

For the end-to-end joint model:

```python
from frame_semantic_transformer.training import train

model, tokenizer = train(
    base_model="google/flan-t5-base",
    joint_model=True,  # Single-pass prediction
    batch_size=8,
    max_epochs=15,
    lr_scheduler="cosine_warmup",
    precision="16-mixed",
    output_dir="/content/joint_model",
)
```

### Using Your Trained Model Later

After saving to Google Drive, you can load it in future sessions:

```python
from frame_semantic_transformer import FrameSemanticTransformer

# Mount Drive
from google.colab import drive
drive.mount('/content/drive')

# Load your model
parser = FrameSemanticTransformer("/content/drive/MyDrive/frame_semantic_model")
result = parser.detect_frames("I walked to the store.")
```

Or download the model folder and use it locally:

```python
# On your local machine
parser = FrameSemanticTransformer("/path/to/downloaded/model")
```

---

## Configuration Options

### Supported Base Models

```python
# Standard T5
"t5-small", "t5-base", "t5-large", "t5-3b", "t5-11b"

# Flan-T5 (Recommended - instruction-tuned)
"google/flan-t5-small"   # 80M params
"google/flan-t5-base"    # 250M params (default)
"google/flan-t5-large"   # 780M params
"google/flan-t5-xl"      # 3B params
"google/flan-t5-xxl"     # 11B params
```

### Learning Rate Schedulers

| Scheduler | Description |
|-----------|-------------|
| `"cosine_warmup"` | Linear warmup + cosine decay (default, recommended) |
| `"one_cycle"` | OneCycleLR for super-convergence |
| `"exponential"` | Exponential decay (legacy behavior) |

### Precision Options

| Value | Description |
|-------|-------------|
| `32` | Full precision (default) |
| `16` | Half precision |
| `"16-mixed"` | Mixed precision (recommended for speed) |
| `"bf16-mixed"` | BFloat16 mixed precision |

### All Training Parameters

```python
train(
    # Model
    base_model="google/flan-t5-base",  # Base model to fine-tune
    joint_model=False,                  # Use end-to-end joint model

    # Data
    batch_size=8,
    num_workers=4,                      # DataLoader workers
    balance_tasks=True,                 # Balance task types in training
    max_task_duplication_factor=2,

    # Training
    max_epochs=10,
    lr=1e-4,
    lr_scheduler="cosine_warmup",
    warmup_ratio=0.1,
    lr_gamma=1.0,                       # For exponential scheduler
    accumulate_grad_batches=1,
    precision=32,

    # Early stopping
    early_stopping_patience_epochs=0,   # 0 = disabled
    skip_initial_epochs_validation=0,

    # Checkpointing
    output_dir="outputs",
    save_only_last_epoch=False,
    remove_non_optimal_models=True,
    resume_from_checkpoint=None,

    # Custom loaders
    inference_loader=None,
    training_loader=None,

    # PyTorch Lightning
    pl_callbacks=None,
    pl_loggers=None,
)
```

---

## Output Format

### DetectFramesResult

```python
@dataclass
class DetectFramesResult:
    sentence: str              # Original input sentence
    trigger_locations: list[int]  # Character positions of triggers
    frames: list[FrameResult]  # Detected frames
```

### FrameResult

```python
@dataclass
class FrameResult:
    name: str                  # Frame name (e.g., "Becoming_aware")
    trigger_location: int      # Character position of trigger
    frame_elements: list[FrameElementResult]
```

### FrameElementResult

```python
@dataclass
class FrameElementResult:
    name: str   # Element name (e.g., "Cognizer")
    text: str   # Extracted text (e.g., "I")
```

### Example Output

```python
result = parser.detect_frames("John gave Mary a book.")

# result.sentence = "John gave Mary a book."
# result.trigger_locations = [5]
# result.frames = [
#     FrameResult(
#         name="Giving",
#         trigger_location=5,
#         frame_elements=[
#             FrameElementResult(name="Donor", text="John"),
#             FrameElementResult(name="Recipient", text="Mary"),
#             FrameElementResult(name="Theme", text="a book"),
#         ]
#     )
# ]
```

---

## Joint Model Format

The joint model uses a unified input/output format:

**Input:** `"PARSE: {sentence}"`

**Output:** `"FRAME {name} <trig>{trigger}</trig> | {Element}={text} | ..."`

Multiple frames are separated by `||`:

```
FRAME Giving <trig>gave</trig> | Donor=John | Recipient=Mary | Theme=a book
```

---

## Tips for Best Results

1. **Use Flan-T5**: The instruction-tuned Flan-T5 models significantly outperform standard T5.

2. **Modern LR Schedule**: Use `lr_scheduler="cosine_warmup"` for stable training.

3. **Gradient Accumulation**: If GPU memory is limited, use `accumulate_grad_batches` to achieve larger effective batch sizes.

4. **Mixed Precision**: Use `precision="16-mixed"` for ~2x faster training with minimal accuracy loss.

5. **Joint Model**: For best accuracy, train with `joint_model=True` to eliminate cascade errors.

6. **Batch Processing**: Use `detect_frames_bulk()` for multiple sentences - it's much faster than calling `detect_frames()` in a loop.
