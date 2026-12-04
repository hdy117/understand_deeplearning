"""Build the answer-me-with-html draft for ``vae_teaching_guide.md``.

The Markdown guide keeps Mermaid diagrams; ``am`` needs its own ``flow``
component.  This script swaps each Mermaid block (by position) for a hand
written flow, adds the frontmatter, and drops the body ``#`` title and
standalone ``---`` rules.  Run it after editing the guide, then render with::

    node <skill>/scripts/am.mjs render vae_teaching_guide_am_draft.md \
        -o vae_teaching_guide.html --no-open
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "vae_teaching_guide.md"
DRAFT = ROOT / "vae_teaching_guide_am_draft.md"

FRONTMATTER = """---
template: doc
title: VAE 教学文档
subtitle: 从「采样不出来」到 latent token
file: vae-teaching-guide
lang: zh
source: vae.py · train_vae.py
style: 80
---
"""

# One entry per Mermaid block, in document order.
FLOWS: list[str] = [
    # 0. three paths
    """```flow LR
z ~ N(0, I) -> Decoder -> new image
image x -> Encoder -> mu and logvar
mu and logvar -> z = mu + sigma * eps
eps ~ N(0, I) -> z = mu + sigma * eps
z = mu + sigma * eps -> Decoder: training pass
Decoder -> x_hat
x_hat -> loss
image x -> loss
```""",
    # 1. ELBO identity
    """```flow TB
log p_theta(x) -> ELBO
log p_theta(x) -> gap KL
ELBO -> reconstruction term
ELBO -> KL term
gap KL -> approx posterior: q_phi
gap KL -> true posterior: p_theta
```""",
    # 2. reparameterization gradient path
    """```flow LR
image x -> Encoder
Encoder -> mu
Encoder -> logvar
logvar -> sigma = exp(0.5 logvar)
mu -> z = mu + sigma eps
sigma = exp(0.5 logvar) -> z = mu + sigma eps
eps ~ N(0, I) -> z = mu + sigma eps
z = mu + sigma eps -> Decoder -> loss
loss --> mu
loss --> sigma = exp(0.5 logvar)
loss --> eps ~ N(0, I): no gradient
```""",
    # 3. encoder / decoder shape flow (two linear diagrams avoid shared nodes)
    """Encoder path:

```flow TB
image 3x32x32 -> block1 3 to 32 stride 1
block1 3 to 32 stride 1 -> 32x32x32
32x32x32 -> block2 32 to 64 stride 2
block2 32 to 64 stride 2 -> 16x16x64
16x16x64 -> block3 64 to 128 stride 2
block3 64 to 128 stride 2 -> 8x8x128
8x8x128 -> block4 128 to 256 stride 1
block4 128 to 256 stride 1 -> 8x8x256
8x8x256 -> 1x1 head
1x1 head -> mu and logvar 8x8xC
mu and logvar 8x8xC -> z 8x8xC
```

Decoder path:

```flow TB
z 8x8xC -> conv C to 256
conv C to 256 -> 8x8x256 decoder
8x8x256 decoder -> block 256 to 128
block 256 to 128 -> 8x8x128 decoder
8x8x128 decoder -> upsample block 128 to 64
upsample block 128 to 64 -> 16x16x64 decoder
16x16x64 decoder -> upsample block 64 to 32
upsample block 64 to 32 -> 32x32x32 decoder
32x32x32 decoder -> conv to 3 and sigmoid
conv to 3 and sigmoid -> image 3x32x32 out
```""",
    # 4. one training batch
    """```flow TB
batch images 512x3x32x32 -> forward with sampled latent
forward with sampled latent -> autocast fp16 encode decode
autocast fp16 encode decode -> vae_loss
vae_loss -> scaler scale backward
scaler scale backward -> unscale and clip grad
unscale and clip grad -> optimizer step and scaler update
optimizer step and scaler update -> next batch
next batch -> epoch end evaluate with posterior mean
epoch end evaluate with posterior mean -> scheduler step and save
```""",
    # 5. latent token reshape
    """```flow LR
latent B C 8 8 -> flatten dim 2
flatten dim 2 -> B C 64
B C 64 -> transpose 1 2
transpose 1 2 -> B 64 C
B 64 C -> Flow Transformer
Flow Transformer -> B 64 C out
B 64 C out -> transpose back
transpose back -> reshape B C 8 8
reshape B C 8 8 -> VAE decoder
```""",
    # 6. two-stage pipeline
    """Stage 1, VAE:

```flow LR
image -> Encoder -> real latent
real latent -> Decoder -> reconstruction
```

Stage 2, Flow Matching:

```flow LR
noise z0 standard normal -> Flow model -> generated latent
generated latent -> VAE decoder -> generated image
real latent --> Flow model: training target
```""",
]


def strip_body_title(text: str) -> str:
    """Drop the first level-1 heading; the frontmatter carries the title."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("# "):
            del lines[index]
            break
    return "\n".join(lines)


def strip_standalone_rules(text: str) -> str:
    """Remove `---` separators outside frontmatter and code fences."""
    out: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if not in_fence and line.strip() == "---":
            continue
        out.append(line)
    return "\n".join(out)


def replace_mermaid(text: str) -> str:
    pattern = re.compile(r"```mermaid\n.*?```", re.S)
    blocks = pattern.findall(text)
    if len(blocks) != len(FLOWS):
        raise RuntimeError(
            f"expected {len(FLOWS)} mermaid blocks, found {len(blocks)}"
        )
    index = 0

    def substitute(match: re.Match[str]) -> str:
        nonlocal index
        value = FLOWS[index]
        index += 1
        return value

    return pattern.sub(substitute, text)


def main() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    text = strip_body_title(text)
    text = replace_mermaid(text)
    text = strip_standalone_rules(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    DRAFT.write_text(FRONTMATTER + "\n" + text.strip() + "\n", encoding="utf-8")
    print(f"wrote {DRAFT}")


if __name__ == "__main__":
    main()
