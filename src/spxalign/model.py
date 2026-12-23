"""Standalone inference, no remote code or hub downloads."""

from contextlib import contextmanager
import hashlib
import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file
from scipy.signal import resample_poly
from . import core as c
from . import normalize_quality
from . import meeting as meet
from .longform import Long, language, record


def audio16k(audio):
    if isinstance(audio, (str, Path)):
        data, rate = sf.read(audio, dtype="float32", always_2d=False)
    elif isinstance(audio, tuple) and len(audio) == 2:
        data, rate = audio
    else:
        raise ValueError("Pass an audio file or (waveform, sample_rate).")
    if isinstance(data, torch.Tensor):
        data = data.detach().cpu().numpy()
    data = np.asarray(data)
    if not (data.ndim == 1 or data.ndim == 2 and 1 <= data.shape[1] <= 32):
        raise ValueError("Audio must have shape [samples] or [samples, channels].")
    if data.dtype.kind not in "iuf":
        raise ValueError("Audio must contain real float or integer samples")
    if (
        not isinstance(rate, (int, float, np.integer, np.floating))
        or not math.isfinite(float(rate))
        or int(rate) != rate
    ):
        raise ValueError("Expected a whole sample rate in Hz")
    rate = int(rate)
    if rate < 4000 or rate > 384000:
        raise ValueError("Unsupported sample rate")
    if len(data) < rate * 0.08:
        raise ValueError("Need at least 80 ms of audio")
    if data.dtype.kind in "iu":
        offset = 0 if data.dtype.kind == "i" else 2 ** (data.dtype.itemsize * 8 - 1)
        data = (data.astype("f") - offset) / (2 ** (data.dtype.itemsize * 8 - 1))
    data = data.astype("f", copy=False)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite waveform")
    if data.ndim == 2:
        data = data.mean(axis=1)
    if rate != 16000:
        k = math.gcd(rate, 16000)
        data = resample_poly(data, 16000 // k, rate // k)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite resampled waveform")
    if float(data.max() - data.min()) < 1.0e-7:
        raise ValueError("No usable audio variation")
    return np.array(
        data,
        order="C",
        dtype="f",
        copy=not (data.flags.writeable and data.flags.c_contiguous),
    )


# PyTorch TF32 switches are process-wide. Serialize package calls and restore
# prior flags even on failure. Use a dedicated process alongside unrelated CUDA workloads.
_precision_lock = threading.RLock()


@contextmanager
def _math_mode(device, precision):
    if precision not in ("fp32", "fp16", "bf16", "auto"):
        raise ValueError("Precision must be auto, fp32, fp16, or bf16")
    if device.type == "cpu" and precision in ("bf16", "fp16"):
        raise ValueError("Use auto or fp32 on CPU")
    context = (
        torch.cuda.device(device) if device.type == "cuda" else torch.device("cpu")
    )
    with _precision_lock, context:
        if precision == "auto":
            precision = (
                "bf16"
                if device.type == "cuda" and torch.cuda.is_bf16_supported()
                else "fp32"
            )
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 is not supported on this GPU")
        token = c.runtime_precision.set(precision)
        saved = None
        try:
            if device.type == "cuda" and precision == "fp32":
                saved = (
                    torch.backends.cuda.matmul.allow_tf32,
                    torch.backends.cudnn.allow_tf32,
                )
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            yield precision
        finally:
            c.runtime_precision.reset(token)
            if saved is not None:
                (
                    torch.backends.cuda.matmul.allow_tf32,
                    torch.backends.cudnn.allow_tf32,
                ) = saved


def _review_region(words, spans):
    """Flag one ambiguous pause in a repeated phrase or an isolated stretched word."""
    spans = np.asarray(spans, dtype=np.float64)
    if spans.ndim != 2 or spans.shape[1] != 2:
        return None
    gaps = np.flatnonzero(spans[1:, 0] - spans[:-1, 1] >= 1.0) + 1
    if not gaps.size:
        return None
    tokens = [word.casefold() for word in words]
    regions = set()
    for edge in gaps:
        # A pause can split a phrase repeated on either side of it.
        for size in range(2, min(6, len(tokens) // 2) + 1):
            lo = max(size, edge - size + 1)
            hi = min(len(tokens) - size, edge + size - 1)
            for mid in range(lo, hi + 1):
                if mid == edge or tokens[mid - size : mid] != tokens[mid : mid + size]:
                    continue
                if np.count_nonzero((gaps > mid - size) & (gaps < mid + size)) == 1:
                    regions.add((mid, int(edge)))
        # A weak endpoint can stretch a word all the way to the next turn.
        for pos in (edge - 1, edge):
            if spans[pos, 1] - spans[pos, 0] >= 2.0:
                regions.add((int(pos), int(pos)))
    return next(iter(regions)) if len(regions) == 1 else None


def _confirmed_region(original, proposal, mid, edge):
    """Change only a disputed interval, with stable timestamps on either side."""
    original, proposal = np.asarray(original), np.asarray(proposal)
    if proposal.shape != original.shape or not np.isfinite(proposal).all():
        return None
    if mid == edge:
        # Keep one endpoint, require a credible shorter word inside the old span.
        a, b = proposal[mid]
        start, end = original[mid]
        if not (0.060 <= b - a <= 1.0 and min(abs(a - start), abs(b - end)) <= 0.080):
            return None
        lo, hi = mid, mid + 1
    else:
        if proposal[mid, 0] - proposal[mid - 1, 1] < 1.0:
            return None
        if proposal[edge, 0] - proposal[edge - 1, 1] >= 1.0:
            return None
        lo, hi = sorted((mid, edge))
    if (
        np.any(np.abs(original[:lo] - proposal[:lo]) > 0.080)
        or np.any(np.abs(original[hi:] - proposal[hi:]) > 0.080)
        or (lo and proposal[lo, 0] < original[lo - 1, 1])
        or (hi < len(original) and proposal[hi - 1, 1] > original[hi, 0])
    ):
        return None
    return slice(lo, hi)


class ForcedAligner:
    """Load an offline SPX model checkpoint from a directory.

    Use align(audio, transcript) for one clip, and align_batch for multiple
    recordings. Each timestamp refers to the original input signal in seconds.
    """

    def __init__(
        self,
        folder,
        device="auto",
        verify=True,
        quality="fast",
        precision="auto",
        profile="general",
        review=False,
        window_batch_size=4,
    ):
        quality = normalize_quality(quality)
        if profile not in ("general", "phone"):
            raise ValueError("Expected general or phone")
        self.profile = profile
        if not isinstance(review, bool):
            raise TypeError("review must be True or False")
        self.review = review
        if (
            isinstance(window_batch_size, bool)
            or not isinstance(window_batch_size, (int, np.integer))
            or not 1 <= window_batch_size <= 4
        ):
            raise ValueError("Expected window_batch_size in [1, 4]")
        self.window_batch_size = int(window_batch_size)
        self.quality = quality
        self.precision = precision
        root = Path(folder).resolve()
        self.meta = json.loads((root / "model.json").read_text())
        model = root / "weights.safetensors"
        if verify:
            from .integrity import verify_metadata

            verify_metadata(root, self.meta)
            with model.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != self.meta["sha256"]:
                    raise ValueError("Model checksum mismatch")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Expected CPU or CUDA")
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError(
                    "CUDA is unavailable. Use device='cpu' or install a CUDA build of PyTorch."
                )
            if (
                self.device.index is not None
                and self.device.index >= torch.cuda.device_count()
            ):
                raise ValueError("CUDA device index outside the visible device list")
        if precision not in ("auto", "bf16", "fp16", "fp32"):
            raise ValueError("Precision must be auto, fp32, bf16 or fp16")
        if self.device.type == "cpu" and precision not in ("auto", "fp32"):
            raise ValueError("Use auto or fp32 on CPU")
        self.cfg = SimpleNamespace(**self.meta["rules"])
        self._lock = threading.RLock()
        self.net = c.JointAligner(root / "config" / "legacy", root / "config" / "qwen")
        self.mods = {"en": c.Letters(), "zh": c.Han()}
        choices = {
            "Dense": c.Dense,
            "PhoneDense": c.PhoneDense,
            "PairEdge": c.PairEdge,
            "LexicalEdge": c.LexicalEdge,
            "FineSpeechEdge": c.FineSpeechEdge,
            "SpeechEdge": c.SpeechEdge,
            "HanEdge": c.HanEdge,
        }
        self.head = {
            k: choices[self.meta[k]["kind"]](**self.meta[k]["arguments"])
            for k in ["zh", "en"]
        }
        self.grid = (
            c.AcousticPath(**self.meta["acoustic90"])
            if "acoustic90" in self.meta
            else c.Grid()
        )
        self.gridzh = c.Grid()
        self.old = c.Refiners()
        self.nn = torch.nn.ModuleDict(
            dict(
                backbone=self.net,
                latin=self.mods["en"],
                han=self.mods["zh"],
                fine_en=self.head["en"],
                fine_zh=self.head["zh"],
                legacy=self.old,
                grid=self.grid,
                gridzh=self.gridzh,
            )
        )
        if getattr(self.cfg, "long71", None):
            arm = self.cfg.long71.split("_")[0]
            self.nn["speaker"] = meet.Talker()
            self.nn["context"] = (
                meet.RobustAnchor(arm)
                if arm == "hierarchy"
                else meet.SpeechAnchor(48, voice=arm != "acoustic")
            )
        if getattr(self.cfg, "channel74", None):
            if "speaker" not in self.nn:
                self.nn["speaker"] = meet.Talker()
            self.nn["channel"] = (
                meet.CompetitionGrid(**self.meta["competition93"])
                if "competition93" in self.meta
                else meet.ChannelGrid(self.cfg.channel74)
            )
        if "risk79" in self.meta:
            from .reliability import Reliability

            self.nn["risk79"] = Reliability(**self.meta["risk79"])
        if "long89" in self.meta:
            from .windows import WindowScorer

            self.nn["long89"] = WindowScorer(**self.meta["long89"])
        if "review85" in self.meta:
            from .reliability import Reliability

            self.nn["review85"] = Reliability(**self.meta["review85"])
        if "vote81" in self.meta:
            from .consensus import Voter

            self.nn["vote81"] = Voter(**self.meta["vote81"])
        if "mixgrid" in self.meta["submodules"]:
            self.nn["mixgrid"] = c.Grid()
        if "mixhead" in self.meta["submodules"]:
            self.nn["mixhead"] = c.HanEdge()
        if "shield104" in self.meta["submodules"]:
            self.nn["shield104"] = c.Grid()
        if "denoise112" in self.meta["submodules"]:
            from .denoise import SubbandDenoiser

            self.nn["denoise112"] = SubbandDenoiser()
        if "clock103" in self.meta:
            from .refinement import ResidualCalibrator

            self.nn["clock103"] = ResidualCalibrator(**self.meta["clock103"])
        if "phonehead" in self.meta["submodules"]:
            self.nn["phonehead"] = c.HanEdge()
        if "phonegrid" in self.meta["submodules"]:
            self.nn["phonegrid"] = c.Grid()
        if self.profile == "phone" and "phonegrid" not in self.nn:
            raise ValueError("No phone preset in these weights")
        if quality == "pro" and "vote81" not in self.nn:
            raise ValueError("No consensus model in these weights")
        if "enhance130" in self.meta:
            from .enhancement import ResidualSuppressor

            self.nn["enhance130"] = ResidualSuppressor()
        self.nn.load_state_dict(
            load_file(str(model), device="cpu"), strict=True, assign=True
        )
        # Preserve references to the loaded fp32 tensors. Changing the requested
        # precision must not widen an already rounded copy.
        self._source_params = []
        self._backbone_dtype = torch.float32
        if self.device.type == "cuda":
            for layer in self.net.modules():
                if type(layer) in (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d):
                    for key, value in layer.named_parameters(recurse=False):
                        if value.dtype != torch.float32:
                            raise ValueError("Expected fp32 backbone")
                        self._source_params.append((layer, key, value.detach()))
        self.nn.to(self.device).requires_grad_(False).eval()
        if "channel" in self.nn:
            self.nn["channel"].to(memory_format=torch.channels_last)
        if sum(p.numel() for p in self.nn.parameters()) != self.meta["parameters"]:
            raise ValueError("Unexpected parameter count")
        self.level = c.attach(self.net)
        self.capture = c.hooks(self.net)
        if self.device.type == "cuda":
            # Only right-padded input is used here. Avoid the long prefix sum in the default mask.
            from types import MethodType

            def simplemask(
                layer, feature_vector_length, attention_mask, add_adapter=None
            ):
                lengths = layer._get_feat_extract_output_lengths(
                    attention_mask.sum(-1), add_adapter=add_adapter
                )
                lengths = torch.where(
                    lengths > 0, lengths, feature_vector_length + lengths
                )
                return (
                    torch.arange(feature_vector_length, device=attention_mask.device)[
                        None, :
                    ]
                    < lengths[:, None]
                )

            a = self.net.legacy.audio
            a._get_feature_vector_attention_mask = MethodType(simplemask, a)
            # Wav2Vec2 transformer, Transformers 4.57.6. Our single-clip batches have no right padding.
            # Use a broadcastable bias for true padded batches rather than synchronizing to test all().
            # Performance optimization only; unrecognized backends keep their native implementation.
            enc = a.encoder
            if getattr(a.config, "_attn_implementation", None) == "sdpa" and hasattr(
                enc, "_update_full_mask"
            ):
                # SDPA selects different math with an all-zero bias vs no bias.
                # Reproduce the native all-valid decision from the exact convolution geometry.
                field = stride = 1
                for k, hop in zip(
                    a.config.conv_kernel, a.config.conv_stride, strict=True
                ):
                    field += (k - 1) * stride
                    stride *= hop
                self.net._spx_geometry = field, stride
                enc._spx_all_valid = False

                def key_bias(layer, attention_mask, inputs_embeds):
                    if attention_mask is None or layer._spx_all_valid:
                        return None
                    bias = torch.zeros_like(attention_mask, dtype=inputs_embeds.dtype)
                    return bias.masked_fill(
                        ~attention_mask, torch.finfo(inputs_embeds.dtype).min
                    )[:, None, None, :]

                enc._update_full_mask = MethodType(key_bias, enc)
        self.acoustic, self.handles = c.evidence_hooks(self.net)
        c.early_hook(self.net, self.capture)
        self.h = self.acoustic
        self.c = self.capture

    def _linear_precision(self, precision):
        """Reuse CUDA autocast weights on linear and convolutional layers of the dual backbone."""
        target = torch.bfloat16 if precision == "bf16" else torch.float32
        if self.device.type != "cuda" or target == self._backbone_dtype:
            return
        # A failed allocation must leave all the original parameters installed.
        staged = []
        for layer, key, original in self._source_params:
            value = getattr(layer, key) if target == torch.bfloat16 else original
            staged.append(
                (
                    layer,
                    key,
                    torch.nn.Parameter(
                        value.to(device=self.device, dtype=target), requires_grad=False
                    ),
                )
            )
        for layer, key, value in staged:
            setattr(layer, key, value)
        self._backbone_dtype = target

    def _features(self, g, x):
        a = c.pack(self.net, g, x)
        out = c.emit(self.net, self.capture, a)
        f = c.extract(self.capture, a, out)
        if g[0]["language"] == "en":
            c.extra(f, self.capture, g)
            if getattr(self.head["en"], "needs_micro", False):
                c.fine_features(f, a[0], a[1])
        elif hasattr(self.head["zh"], "syllables"):
            c.trace_path(f, self.capture, g)
        l = c.map_evidence(self.mods, self.acoustic, g, f)
        z = c.cpuarr(out, g)
        return f, z, l

    def aligned(self, g, x, short_clip=False):
        active = g[0]["language"] == "en" or (
            g[0]["language"] == "zh"
            and "zh" in getattr(self.cfg, "denoise_lang", "en")
            and self.profile != "phone"
        )
        if "denoise112" in self.nn and active:
            if (
                short_clip
                and self.profile == "general"
                and g[0]["language"] == "en"
                and "enhance130" in self.nn
            ):
                x, _ = self.nn["enhance130"].apply_filter(
                    x, self.nn["denoise112"], self.meta["enhance130"]
                )
            else:
                x, _ = self.nn["denoise112"].apply_mask(x, self.cfg.denoise_rule)
        mode = self.quality
        if mode == "fast":
            return self.once(g, x, quick=short_clip and not self.needs_review)
        if mode == "pro":
            from .views import learned_views

            rule = self.cfg.consensus.get(g[0]["language"], "fast")
            if rule == "fast":
                return self.once(g, x)
            return learned_views(self, g, x, self.nn["vote81"], rule)
        from .views import merged_views

        return merged_views(self, g, x)

    @property
    def needs_review(self):
        return self.review or self.quality != "fast" or self.profile != "general"

    def once(self, g, x, quick=False):
        lang = g[0]["language"]
        assert all(r["language"] == lang for r in g)
        en = lang == "en"
        cfg = self.cfg
        mode = cfg.cut if en else cfg.mixcut if lang == "mixed" else cfg.zhcut
        cg, cx, intervals = c.apply(g, x, mode)
        adapt = en and "channel" in self.nn
        if adapt:
            hidden, hooks = meet.voice_hooks(self.net)
        try:
            v, z, l = self._features(cg, cx)
        finally:
            if adapt:
                for hook in hooks:
                    hook.remove()
        model = self.grid if en else self.gridzh
        codeswitch = lang == "mixed" and self.profile != "phone"
        if codeswitch and "mixgrid" in self.nn:
            model = self.nn["mixgrid"]
        if not en and self.profile == "phone":
            model = self.nn["phonegrid"]
        spec = c.book_grid[cfg.eng] if en else (1.0, 0.0, 0.0, 0.0, 0.125, 8.0)
        packed = c.pack_grid(cg, cx, z, l)
        primary = (
            ((packed[0], v), *packed[1:]) if hasattr(model, "acoustic") else packed
        )
        if (
            adapt
            and self.device.type == "cuda"
            and len(cg) == 1
            and "shield104" in self.nn
            and cfg.shield_rule == "sparse"
        ):
            from .fusion import fuse_by_reliability

            # Keep the original full-batch path for two or more examples.
            # At either end of the sparse gate only one proposal contributes.
            r = cg[0]
            density = len(r["words"]) / r["seconds"]
            sparse = min(1.0, max(0.0, (3.85 - density) / 1.74))
            aux = meet.channel_signals(cg, z, l, hidden, self.nn["speaker"])
            del hidden

            def proposal(head, features):
                y = c.grid_call(head, features, cg, z)[0]
                return y, meet.speech_occupancy(r["words"], r["seconds"], y, aux[0])

            a, pa = (
                proposal(self.nn["shield104"], packed) if sparse > 0.0 else (None, None)
            )
            b, pb = proposal(model, primary) if sparse < 1.0 else (None, None)
            dialog = None
            if any(
                info is not None and info["absent"] + 0.5 * info["overlap"] > 0.14
                for info in (pa, pb)
            ):
                dialog = c.grid_call(
                    self.nn["channel"], meet.add_channels(packed, aux), cg, z
                )[0]
            if sparse == 0.0:
                merged = meet.combine_predictions(b, dialog, pb, "micro")
            elif sparse == 1.0:
                merged = meet.combine_predictions(a, dialog, pa, "micro")
            else:
                merged = fuse_by_reliability(a, b, dialog, pa, pb, "sparse")
            pred = [merged]
        else:
            pred = c.grid_call(model, primary, cg, z)
            if adapt:
                aux = meet.channel_signals(cg, z, l, hidden, self.nn["speaker"])
                alt = c.grid_call(self.nn["channel"], meet.add_channels(packed, aux), cg, z)
                if "shield104" in self.nn:
                    from .fusion import fuse_by_reliability

                    first = c.grid_call(self.nn["shield104"], packed, cg, z)
                    pred = [
                        meet.merge_tracks(a, b, d, r, y, cfg.shield_rule, fuse_by_reliability)
                        for a, b, d, r, y in zip(first, pred, alt, cg, aux, strict=True)
                    ]
                else:
                    pred = [
                        meet.combine_predictions(
                            a,
                            b,
                            meet.speech_occupancy(r["words"], r["seconds"], a, y),
                            cfg.channel_gate,
                        )
                        for a, b, r, y in zip(pred, alt, cg, aux)
                    ]
                del hidden
        if en and any("prior_clock" in r for r in cg):
            pred = meet.guide_anchors(cg, intervals, pred)
        if en and getattr(cfg, "gap_scale", 0.0):
            q = [
                c.solve_path(
                    r,
                    em,
                    ev,
                    pd,
                    spec,
                    cfg.gap_scale,
                    getattr(cfg, "limit_scale", 1.0),
                    graph=graph,
                )
                for r, em, ev, pd, graph in zip(cg, z, l, pred, packed[4])
            ]
        else:
            q = [
                c.gridblend(r, em, ev, pd, spec)
                for r, em, ev, pd in zip(cg, z, l, pred)
            ]
        b = c.oldrun(self.old, cg, cx, q, self.capture["audio"])
        if en:
            pp, info = c.pairout(self.head["en"], v, q, cg)
            adj = [
                c.project(
                    c.select_candidate(
                        orig,
                        pp[:, i, : len(t)],
                        None if info is None else info[:, i, : len(t)],
                        cfg.eng_post,
                    ),
                    r["seconds"],
                    0.010,
                )
                for i, (orig, t, r) in enumerate(zip(b, q, cg))
            ]
            cert = [pp[6, i, : len(t)] for i, t in enumerate(q)]
        else:
            post = cfg.mix_post if lang == "mixed" else cfg.han_post
            zhhead = (
                self.nn["mixhead"]
                if codeswitch and "mixhead" in self.nn
                else self.head["zh"]
            )
            if self.profile == "phone" and "phonehead" in self.nn:
                zhhead = self.nn["phonehead"]
            pp = c.propose(zhhead, v, q, cg)
            adj = [
                c.project(
                    c.select_nonlatin(t, orig, pp[:, i, : len(t)], post), r["seconds"], 0.010
                )
                for i, (orig, t, r) in enumerate(zip(b, q, cg))
            ]
            cert = [pp[4, i, : len(t)] for i, t in enumerate(q)]
        if (not quick or en) and ("risk79" in self.nn or self.quality == "pro"):
            from .reliability import observations

            self.alignment_signals = observations(
                cg, q, b, adj, z, l, pred, pp, info if en else None
            )
            if en and "clock103" in self.nn:
                from .refinement import describe_residual, predict_residual, apply_corrections

                rows = [
                    describe_residual(u, w, y, e, pp[:, i, : len(u)])
                    for i, (u, w, y, e) in enumerate(
                        zip(q, b, adj, self.alignment_signals, strict=True)
                    )
                ]
                acts = predict_residual(self.nn["clock103"], rows)
                adj = [
                    c.project(
                        apply_corrections(y, acts[:, i], pp[:, i], cfg.clock_rule),
                        r["seconds"],
                        0.01,
                    )
                    for i, (r, y) in enumerate(zip(cg, adj, strict=True))
                ]
                if not quick:
                    self.alignment_signals = observations(cg, q, b, adj, z, l, pred, pp, info)
            if (
                not quick
                and "review85" in self.nn
                and not getattr(self, "_skip_evidence", False)
            ):
                from .evidence import extra_evidence

                self.evidence_signals = [
                    np.concatenate((u, extra_evidence(r["words"], clock, e[0])), 1)
                    for u, r, clock, e in zip(self.alignment_signals, cg, adj, l, strict=True)
                ]
        return [
            (c.project_track(c.invert(t, sep, w), r["seconds"]), conf)
            for r, w, t, sep, conf in zip(g, x, adj, intervals, cert)
        ]

    def predict(self, rows, waves):
        return [t for t, _ in self.aligned(rows, waves)]

    def _short_predictions(self, group):
        rows = [row for _, row, _ in group]
        waves = [wave for _, _, wave in group]
        predictions = self.aligned(rows, waves, short_clip=True)
        risk = [None] * len(group)
        if self.needs_review and "risk79" in self.nn:
            from .reliability import risk_scores

            risk = risk_scores(self.nn["risk79"], self.alignment_signals)
            if "review85" in self.nn:
                observed = risk_scores(self.nn["review85"], self.evidence_signals)
                risk = [
                    np.column_stack((u, v[:, 5]))
                    for u, v in zip(risk, observed, strict=True)
                ]
        return list(zip(predictions, risk, strict=True))

    @torch.inference_mode()
    def align_batch(self, audios, texts, languages=None, batch_size=8):
        """Group up to batch_size recordings. Use 1 for single-file equivalence.

        Longer recordings use the same window_batch_size as align().
        """
        if (
            isinstance(texts, (str, bytes))
            or isinstance(languages, (str, bytes))
            or isinstance(audios, (str, bytes, Path))
        ):
            raise TypeError("Pass lists to align_batch or use align for one clip")
        n = len(audios)
        if languages is None:
            languages = ["auto"] * n
        if not (len(texts) == len(languages) == n):
            raise ValueError("Audio, text, and language counts must match")
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, (int, np.integer))
            or not 1 <= batch_size <= 32
        ):
            raise ValueError("Expected batch_size in [1, 32]")
        data = []
        for i, (wav, text, lng) in enumerate(zip(audios, texts, languages)):
            x = audio16k(wav)
            if not isinstance(text, str):
                raise TypeError("Expected a transcript string")
            if c.ACTION_RE.search(text):
                raise ValueError(
                    "Supply the spoken transcript only. Bracketed events are not lexical words."
                )
            tokens = [w.text for w in c.units(text)]
            if not tokens:
                raise ValueError("Transcript has no spoken units")
            if len(tokens) * 320 + 400 > len(x):
                raise ValueError("Transcript exceeds acoustic resolution")
            if lng in ("auto", None):
                lng = language(tokens)
            if lng not in ("en", "zh", "mixed"):
                raise ValueError("language must be en, zh, mixed or auto")
            g = record(tokens, len(x) / 16000.0, lng)
            g["text"] = text
            data.append((i, g, x))
        results = [None] * n

        def store(i, g, t, meta, evidence=None):
            spans = np.array(t, dtype=np.float64)
            if (
                not np.isfinite(spans).all()
                or len(t) != len(g["words"])
                or not np.all(np.diff(spans.flatten()) >= -0.00001)
                or not np.all(spans[:, 1] > spans[:, 0])
            ):
                raise ValueError("No valid monotone alignment for this transcript")
            timestamps = [
                dict(word=token, start=round(float(a), 5), end=round(float(b), 5))
                for token, (a, b) in zip(g["words"], t)
            ]
            if evidence is not None:
                # Scores are model estimates for review, not an ASR verdict or calibrated probabilities.
                for item, row in zip(timestamps, evidence, strict=True):
                    item.update(
                        review_score=round(float(1.0 - row[2]), 5),
                        mismatch_score=round(float(row[5]), 5),
                        far_score=round(float(1.0 - row[4]), 5),
                    )
                    if len(row) > 7:
                        item["asr_review_score"] = round(float(row[7]), 5)
                meta["risk_basis"] = (
                    "overlap" if meta.get("windows", 1) > 1 else "single_view"
                )
            results[i] = dict(
                profile=self.profile,
                language=g["language"],
                seconds=g["seconds"],
                text=g["text"],
                words=timestamps,
                precision=chosen_precision,
                details=meta,
            )

        with self._lock, _math_mode(self.device, self.precision) as chosen_precision:
            self._linear_precision(chosen_precision)
            ctx = c.runtime_device.set(self.device)
            try:
                groups = {}
                for i, g, x in data:
                    if g["seconds"] > 29.9 or len(g["words"]) >= 480:
                        tracker = (
                            meet.AnchoredTrack
                            if g["language"] == "en"
                            and getattr(self.cfg, "long71", None)
                            else Long
                        )
                        # Window grouping belongs to this recording, independent of
                        # how many other recordings the caller submitted.
                        long = tracker(self, bs=self.window_batch_size)
                        scope = c.within_recording.set(True)
                        try:
                            y, _, details = long.align(g["words"], x, g["language"])
                        finally:
                            c.within_recording.reset(scope)
                        store(i, g, y, details, getattr(long, "window_risk", None))
                    else:
                        groups.setdefault(g["language"], []).append((i, g, x))
                for group in groups.values():
                    group.sort(key=lambda t: len(t[2]))
                    for j in range(0, len(group), batch_size):
                        sub = group[j : j + batch_size]
                        values = self._short_predictions(sub)
                        for item, ((y, quality), ev) in zip(sub, values, strict=True):
                            i, g, _ = item
                            details = dict(windows=1)
                            if len(sub) > 1 and g["language"] == "en":
                                split = _review_region(g["words"], y)
                                if split is not None:
                                    (alt, scores), evidence = self._short_predictions([item])[0]
                                    keep = _confirmed_region(y, alt, *split)
                                    if keep is not None:
                                        y, quality = y.copy(), quality.copy()
                                        y[keep], quality[keep] = alt[keep], scores[keep]
                                        if ev is not None:
                                            ev = ev.copy()
                                            ev[keep] = evidence[keep]
                                        details["batch_retry"] = True
                            details["posterior_concentration"] = round(
                                float(np.mean(quality)), 5
                            )
                            store(i, g, y, details, evidence=ev)
            finally:
                self.alignment_signals = self.evidence_signals = None
                c.runtime_device.reset(ctx)
                self.acoustic.clear()
                for k in list(self.capture):
                    if k != "handles":
                        del self.capture[k]
        return results

    def align(self, audio, text, language="auto"):
        return self.align_batch([audio], [text], [language])[0]

    def align_tokens(self, audio, tokens, language="auto"):
        """Return one span for each pre-segmented word, including multi-character Chinese words."""
        if isinstance(tokens, str) or not tokens:
            raise ValueError("Expected a non-empty list of spoken word strings")
        if not all(isinstance(w, str) for w in tokens):
            raise ValueError("Spoken units must be strings")
        lengths = [len(c.units(w)) for w in tokens]
        if not all(lengths):
            raise ValueError("Words without spoken characters cannot be aligned")
        result = self.align(audio, " ".join(tokens), language)
        units = result["words"]
        if sum(lengths) != len(units):
            raise ValueError("Token boundaries changed during normalization")
        grouped = []
        offset = 0
        for token, n in zip(tokens, lengths):
            grouped.append(
                dict(
                    word=token,
                    start=units[offset]["start"],
                    end=units[offset + n - 1]["end"],
                )
            )
            if "review_score" in units[offset]:
                for key in (
                    "review_score",
                    "mismatch_score",
                    "far_score",
                    "asr_review_score",
                ):
                    if key not in units[offset]:
                        continue
                    grouped[-1][key] = max(
                        item[key] for item in units[offset : offset + n]
                    )
            offset += n
        # Token lists have no original inter-word spacing or punctuation.
        result.pop("text", None)
        result["words"] = grouped
        return result
