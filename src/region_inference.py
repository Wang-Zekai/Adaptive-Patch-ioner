"""Public entry point for the frozen policies, including dual-view memory fusion and fast inference."""

from collections import defaultdict
from time import perf_counter

import torch
import torch.nn.functional as F

from multiscale import clip_box, load_captioner
from refinement_features import RefinementFeatures
from size_aware import compose, detail_specs, original_specs
from visual_features import tensor_signals


MIB = 1024**2
VISUAL_SIGNALS = {"mean_cosine", "variance_cosine", "dispersion", "aggregation_change", "coherence"}


class RegionCaptioner:
    """Share a single frozen model and its complete text memory across calls."""

    def __init__(self, device="cuda:0", *, fast_projection=True, kv_cache=True):
        self.captioner = load_captioner(device)
        self.device = self.captioner.device
        self.visual = RefinementFeatures(self.captioner, batch_size=1)

        # load_captioner places the pinned upstream source first on sys.path.
        from src.decap import decap

        self.decap = decap
        model = self.captioner.model
        self.tokenizer = model._get_decoder_tokenizer()
        self.family = (model.decoder_config or {}).get("decoder_family")
        self.family = self.family.lower() if self.family else None
        self.eos = decap._get_default_eos_token_id(self.tokenizer, self.family)
        self.period = decap._get_default_full_stop_token_id(self.tokenizer, self.family)

        self.fast_projection = fast_projection
        self.kv_cache = kv_cache
        self.memory = model.im_proj.embs_dataset
        # Precompute [N] inverse norms (2.3 MB) to avoid re-allocating a 1.82 GB normalized copy per call.
        self.inv_norms = self.memory.norm(dim=-1).clamp_min(1e-8).reciprocal()

    def _cosine_sims(self, vectors):
        q = F.normalize(vectors.to(device=self.device, dtype=torch.float32), dim=-1, eps=1e-8)
        sims = q @ self.memory.T
        sims.mul_(self.inv_norms[None, :])
        return sims

    def _project_from_sims(self, sims, *, tau=0.01):
        probs = (sims / tau).softmax(dim=-1)
        emb = probs @ self.memory
        if self.captioner.model.normalize:
            emb = F.normalize(emb, dim=-1, eps=1e-8)
        return emb

    def _project_single(self, vectors, *, tau=0.01):
        if not self.fast_projection and tau == 0.01:
            return self.captioner.model.im_proj.project(vectors.clone(), normalize=self.captioner.model.normalize)
        return self._project_from_sims(self._cosine_sims(vectors), tau=tau)

    def _project_dual_memory(self, original, detail, weights, *, gamma=0.5, tau=0.01):
        """Dual-view optimistic cosine fusion directly in DeCap text-memory similarity space."""
        so = self._cosine_sims(original)
        sd = self._cosine_sims(detail)
        w = weights.to(device=self.device, dtype=torch.float32)[:, None]
        sims = (1.0 - gamma) * ((1.0 - w) * so + w * sd) + gamma * torch.maximum(so, sd)
        return self._project_from_sims(sims, tau=tau)

    def _decode_prefixes(self, prefixes):
        model = self.captioner.model
        if not self.kv_cache:
            return self.decap.decoding_batched(
                model.decoder, prefixes, decoding_method=model.decoding_method,
                tokenizer=self.tokenizer, decoder_family=self.family,
            )
        lm = model.decoder.decoder
        embedding = lm.get_input_embeddings()
        current = model.decoder.clip_project(prefixes).unsqueeze(1)
        history = None
        finished = torch.zeros(len(prefixes), dtype=torch.bool, device=self.device)
        tokens = []
        for step in range(30):
            output = lm(inputs_embeds=current, past_key_values=history, use_cache=True)
            history = output.past_key_values
            logits = output.logits[:, -1, :]
            logits[finished] = -torch.inf
            logits[finished, self.eos] = 0
            new_token = logits.argmax(dim=-1)
            finished |= (new_token == self.eos) | (new_token == self.period)
            next_input = new_token.masked_fill(finished, self.eos)
            tokens.append(next_input if step == 0 else new_token)
            if finished.all():
                break
            current = embedding(next_input[:, None])
        token_lists = torch.stack(tokens, dim=1).tolist()
        decode_tokens = model.decoding_method
        if decode_tokens is None:
            decode_tokens = lambda values: self.decap._decode_token_list(self.tokenizer, values)
        return [
            decode_tokens(values).split("<|endoftext|>", 1)[0].replace("<|startoftext|>", "")
            for values in token_lists
        ]

    def _extract_region(self, image, box, config, patches=None, shape=None):
        if patches is None or shape is None:
            size = self.captioner.model.resize_dim
            patches, shape = self.visual.encode([self.visual.transform(image, size)])
        gate = config.get("gate", {})
        needed = {name for name, _ in gate.get("components", ())}
        if "fixed_signal" in gate:
            needed.add(gate["fixed_signal"])
        get_signals = (
            self.visual.get_signals(patches, shape, image, box)
            if needed & VISUAL_SIGNALS
            else self.visual.get_geometry_signals(image, box)
        )
        signals = tensor_signals([get_signals])
        original = self.visual.pool_original_variant(patches, shape, image, box, original_specs(config, signals)[0])
        address = detail_specs(config, signals)[0]
        if address is None:
            return original, None, signals, 0.0, False

        scale, resolution, preserve_aspect, pool = address
        layout = "letterbox" if preserve_aspect else "square"
        tensor, target = self.visual.prepare_refined_detail(image, box, scale, resolution, layout)
        zoom_patches, zoom_shape = self.visual.encode([tensor])
        area_fraction = box.w * box.h / (image.width * image.height)
        detail = self.visual.pool_variant(zoom_patches, target, zoom_shape, pool, area_fraction=area_fraction)
        fused, weight = compose(config, original, detail, signals)
        return original, (detail, fused), signals, weight, True

    def _fused(self, image, box, config):
        original, detail_pair, _, weight, used = self._extract_region(image, box, config)
        if not used:
            return original, 0.0, False
        return detail_pair[1], weight.item(), True

    @torch.inference_mode()
    def predict(self, image, bbox, config):
        """Caption a single xywh box, with synchronized model-only latency."""
        box = clip_box(bbox, image.size)
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        start = perf_counter()
        if config["id"] == "baseline" and not (self.fast_projection or self.kv_cache):
            caption = self.captioner.predict(image, bbox, "baseline")["caption"]
            weight, used_detail = 0.0, False
        else:
            original, detail_pair, _, weight_t, used_detail = self._extract_region(image, box, config)
            tau = float(config.get("memory_tau", 0.01))
            if not used_detail:
                weight = 0.0
                if not torch.isfinite(original).all().item() or not (original.norm(dim=-1) > 0).all().item():
                    raise ValueError("Expected finite nonzero region features")
                prefix = self._project_single(original, tau=tau)
            else:
                detail, fused = detail_pair
                weight = weight_t.item()
                if config.get("memory_fusion") == "cosine_max":
                    gamma = float(config.get("memory_gamma", 0.5))
                    prefix = self._project_dual_memory(original, detail, weight_t, gamma=gamma, tau=tau)
                else:
                    if not torch.isfinite(fused).all().item() or not (fused.norm(dim=-1) > 0).all().item():
                        raise ValueError("Expected finite nonzero region features")
                    prefix = self._project_single(fused, tau=tau)
            caption = self._decode_prefixes(prefix)[0]
        if cuda:
            torch.cuda.synchronize(self.device)
        elapsed_ms = (perf_counter() - start) * 1e3
        return {
            "caption": caption.strip(),
            "bbox_xywh": list(box.xywh),
            "detail_active": used_detail,
            "detail_weight": weight,
            "inference_ms": elapsed_ms,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(self.device) / MIB if cuda else None,
        }

    @torch.inference_mode()
    def predict_image(self, image, bboxes, config, *, crop_batch_size=8):
        """Caption multiple boxes on one image while encoding the full image only once."""
        if not bboxes:
            return []
        boxes = [clip_box(b, image.size) for b in bboxes]
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        start = perf_counter()

        size = self.captioner.model.resize_dim
        patches, shape = self.visual.encode([self.visual.transform(image, size)])
        gate = config.get("gate", {})
        needed = {name for name, _ in gate.get("components", ())}
        if "fixed_signal" in gate:
            needed.add(gate["fixed_signal"])
        need_visual = bool(needed & VISUAL_SIGNALS)
        sig_rows = [
            self.visual.get_signals(patches, shape, image, box) if need_visual
            else self.visual.get_geometry_signals(image, box)
            for box in boxes
        ]
        signals = tensor_signals(sig_rows)
        o_specs = original_specs(config, signals)
        d_specs = detail_specs(config, signals)
        origs = torch.cat(
            [self.visual.pool_original_variant(patches, shape, image, b, sp) for b, sp in zip(boxes, o_specs, strict=True)],
            dim=0,
        )
        det_vecs = origs.clone()
        active_by_res = defaultdict(list)
        active_flags = []
        for i, (box, addr) in enumerate(zip(boxes, d_specs, strict=True)):
            active_flags.append(addr is not None)
            if addr is not None:
                scale, resolution, preserve_aspect, pool = addr
                layout = "letterbox" if preserve_aspect else "square"
                tensor, target = self.visual.prepare_refined_detail(image, box, scale, resolution, layout)
                active_by_res[resolution].append((i, box, tensor, target, pool))
        for items in active_by_res.values():
            for offset in range(0, len(items), crop_batch_size):
                chunk = items[offset : offset + crop_batch_size]
                z_patches, z_shape = self.visual.encode([item[2] for item in chunk])
                for j, (idx, box, _, target, pool) in enumerate(chunk):
                    area = box.w * box.h / (image.width * image.height)
                    det_vecs[idx : idx + 1] = self.visual.pool_variant(
                        z_patches[j : j + 1], target, z_shape, pool, area_fraction=area
                    )

        fused, weights = compose(config, origs, det_vecs, signals)
        tau = float(config.get("memory_tau", 0.01))
        if config.get("memory_fusion") == "cosine_max":
            gamma = float(config.get("memory_gamma", 0.5))
            active_t = torch.tensor(active_flags, device=self.device, dtype=torch.bool)
            prefixes = torch.empty_like(origs)
            if active_t.any():
                prefixes[active_t] = self._project_dual_memory(
                    origs[active_t], det_vecs[active_t], weights[active_t], gamma=gamma, tau=tau
                )
            if (~active_t).any():
                prefixes[~active_t] = self._project_single(origs[~active_t], tau=tau)
        else:
            prefixes = self._project_single(fused, tau=tau)

        captions = self._decode_prefixes(prefixes)
        if cuda:
            torch.cuda.synchronize(self.device)
        total_ms = (perf_counter() - start) * 1e3
        per_ms = total_ms / len(boxes)
        peak_mib = torch.cuda.max_memory_allocated(self.device) / MIB if cuda else None
        return [
            {
                "caption": cap.strip(),
                "bbox_xywh": list(box.xywh),
                "detail_active": active,
                "detail_weight": float(w),
                "inference_ms": per_ms,
                "peak_allocated_mib": peak_mib,
            }
            for cap, box, active, w in zip(captions, boxes, active_flags, weights.tolist(), strict=True)
        ]
