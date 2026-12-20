# T0 checkpoint

The pinned artifact is `structured.pt` from the **v1.0.0** release. Download it in this checkout after signing into GitHub:

```bash
gh release download v1.0.0 --pattern structured.pt --dir checkpoints
```

Size: 117,863,477 bytes (112.40 MiB).

SHA-256: `ca3e567a4f870c1e6ceef5ed80b4d650a35446494d80ec6e220c4ec700bc5119`.

The checkpoint contains the project-trained seven prediction heads and the selected fine-tuned tail of four DistilBERT layers. It does not contain the complete encoder or tokenizer. The frozen embeddings and first two layers are loaded from the separately installed [DistilBERT base](https://huggingface.co/distilbert/distilbert-base-uncased). The exact original state is retained, so loading the release uses the same T0 as the evaluated version. The selected epoch, thresholds and evidence are in [the T0 evaluation record](../evaluation/raw/t0-finetuning.json).

The derived encoder tensors were modified by supervised training for Language2Motion. The upstream Apache 2.0 terms are retained in [licenses/DistilBERT-Apache-2.0.txt](../licenses/DistilBERT-Apache-2.0.txt). See [the component notices](../THIRD_PARTY.md).
