"""Differentiable forward pass through the FROZEN Kokoro model.

`KModel.forward_with_tokens` is decorated `@torch.no_grad()`, so this
re-implements its body (kokoro/model.py lines 93-118) verbatim without that
decorator. Nothing about the model is changed: every parameter is frozen with
`requires_grad_(False)` and only the style tensor carries gradients. This is
gradient descent on the INPUT, not fine-tuning.

Where gradients actually reach the style vector — traced through the installed
source, not assumed:

  ref_s[:, :128]  (decoder / timbre half)
      Fully differentiable. It is the AdaIN style input to `Decoder.encode`,
      all four `decode` blocks and every resblock in the generator.

  ref_s[:, 128:]  (prosody predictor half)
      PARTIALLY differentiable, and this is the interesting part:
        - duration path SEVERED: `pred_dur = torch.round(duration)` is
          piecewise-constant, so the search can never learn durations by
          gradient (kokoro/model.py:109).
        - harmonic excitation SEVERED: `Generator.forward` wraps the whole
          f0 -> sine-source -> STFT block in `torch.no_grad()`
          (kokoro/istftnet.py:300), so the main pitch-carrying path is cut.
        - what survives: F0_pred / N_pred reach the decode blocks through
          `Decoder.F0_conv` / `N_conv` (kokoro/istftnet.py:409-411), so the
          prosody half gets a real but weak and biased gradient.

Consequence, which `stage3_grad.py` measures rather than assumes: gradient
descent is a good tool for the timbre half and a poor one for the prosody
half, so prosody stays with CMA-ES.
"""
import torch

import paths  # noqa: F401


def get_model(pipeline=None):
    """The frozen KModel, with all parameters detached from autograd."""
    import synth
    pipe = pipeline or synth.get_pipeline()
    model = pipe.model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return pipe, model


def phonemize(pipe, text):
    """Text -> the phoneme string Kokoro will actually use, and hence the row.

    Mirrors KPipeline.__call__'s English branch so the row index we optimize
    is exactly the row synthesis will read.
    """
    _, tokens = pipe.g2p(text)
    out = []
    for gs, ps, tks in pipe.en_tokenize(tokens):
        if ps:
            out.append(ps[:510])
    return out


def tokens_for(model, ps):
    ids = [i for i in (model.vocab.get(p) for p in ps) if i is not None]
    return torch.LongTensor([[0, *ids, 0]])


def forward_grad(model, ps, ref_s, speed=1.0):
    """Differentiable KModel.forward_with_tokens. ref_s: (1,256) with grad.

    Returns (audio, pred_dur). Body copied from kokoro/model.py:93-118 so it
    stays faithful; the only change is the absence of @torch.no_grad().
    """
    input_ids = tokens_for(model, ps)
    input_lengths = torch.full((input_ids.shape[0],), input_ids.shape[-1],
                               dtype=torch.long)
    text_mask = (torch.arange(int(input_lengths.max()))
                 .unsqueeze(0).expand(input_lengths.shape[0], -1)
                 .type_as(input_lengths))
    text_mask = torch.gt(text_mask + 1, input_lengths.unsqueeze(1))

    bert_dur = model.bert(input_ids, attention_mask=(~text_mask).int())
    d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
    s = ref_s[:, 128:]
    d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
    x, _ = model.predictor.lstm(d)
    duration = model.predictor.duration_proj(x)
    duration = torch.sigmoid(duration).sum(axis=-1) / speed
    pred_dur = torch.round(duration).clamp(min=1).long().squeeze()
    indices = torch.repeat_interleave(torch.arange(input_ids.shape[1]), pred_dur)
    pred_aln_trg = torch.zeros((input_ids.shape[1], indices.shape[0]))
    pred_aln_trg[indices, torch.arange(indices.shape[0])] = 1
    pred_aln_trg = pred_aln_trg.unsqueeze(0)
    en = d.transpose(-1, -2) @ pred_aln_trg
    F0_pred, N_pred = model.predictor.F0Ntrain(en, s)
    t_en = model.text_encoder(input_ids, input_lengths, text_mask)
    asr = t_en @ pred_aln_trg
    audio = model.decoder(asr, F0_pred, N_pred, ref_s[:, :128]).squeeze()
    return audio, pred_dur


def grad_split_report(model, ps, base_row, target_emb, tenc):
    """Measure |dL/d(timbre half)| vs |dL/d(prosody half)| on one sentence.

    Direct evidence for the assignment's hint (b): the two halves do not do
    the same kind of work, and they are not even reachable by the same tools.
    """
    # base_row is voice[row], already (1, 256) — the exact shape
    # KPipeline.infer hands to the model as `pack[len(ps)-1]`.
    ref_s = base_row.clone().detach().requires_grad_(True)
    audio, _ = forward_grad(model, ps, ref_s)
    emb = tenc.embed(audio)
    loss = 1.0 - torch.dot(emb, target_emb)
    loss.backward()
    g = ref_s.grad.detach()[0]
    gt = float(g[:128].norm())
    gp = float(g[128:].norm())
    return dict(loss=float(loss), g_timbre=gt, g_prosody=gp,
                ratio=gt / (gp + 1e-12), n_samples=int(audio.shape[-1]))
