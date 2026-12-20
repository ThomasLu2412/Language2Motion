# T0 checkpoint

Download [structured.pt (112.4 MiB)](https://github.com/ThomasLu2412/Language2Motion/releases/download/v1.0.0/structured.pt) into this directory. Alternatively, run the following from the repository root with the GitHub CLI.

```bash
gh release download v1.0.0 --pattern structured.pt --dir checkpoints
```

The launcher reads `checkpoints/structured.pt` by default. Set `L2M_T0_PATH` to use another location. Point `L2M_ENCODER_DIR` at a local [DistilBERT base](https://huggingface.co/distilbert/distilbert-base-uncased) with its tokenizer and configuration.

T0 contains seven prediction heads trained for Language2Motion and four encoder layers fine-tuned on synthetic edit instructions. The base model supplies the frozen embeddings and first two layers. See the [training record](../evaluation/raw/t0-finetuning.json) for the selected epoch and thresholds.

The modified encoder tensors retain the [upstream Apache 2.0 terms](../licenses/DistilBERT-Apache-2.0.txt). See also the [component notices](../THIRD_PARTY.md).
