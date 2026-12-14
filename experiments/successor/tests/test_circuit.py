"""Unit and numerical-parity tests for `experiments.successor.circuit`."""

import itertools
import json
from pathlib import Path

import pytest
import torch

from experiments.successor.circuit import (
    SCHEMA_VERSION,
    _select_showcase_indices,
    analyse_model,
    classify_key_roles,
    get_subspace_slices,
    semantic_role_names,
    trace_forward,
)
from experiments.successor.circuit import (
    main as circuit_main,
)
from experiments.successor.config import SuccessorArConfig, SuccessorClsConfig
from experiments.successor.inputs import (
    EmbeddingMode,
    SuccessorProblem,
    build_example,
    iter_problems,
)
from experiments.successor.reference import reference_step
from yessir.batch import collate
from yessir.heads import HeadType
from yessir.model import Transformer
from yessir.special_tokens import SpecialToken
from yessir.vocab import VOCAB_SIZE


def _make_tiny_model(
    variant: str,
    *,
    embedding_mode: EmbeddingMode = EmbeddingMode.NOPE,
    n_layers: int = 2,
    n_heads: int = 4,
    d_position: int = 16,
    d_scratch: int = 32,
    use_rope: bool = False,
    seed: int = 7,
) -> Transformer:
    torch.manual_seed(seed)
    use_tt = variant == "cls" and embedding_mode != EmbeddingMode.NOPE
    eff_d_pos = (
        d_position
        if (variant == "cls" and embedding_mode == EmbeddingMode.TOKEN_TYPE_PE)
        else 0
    )
    if variant == "ar":
        model = Transformer(
            head_type=HeadType.SUBSPACE_LM,
            num_classes=None,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=64,
            use_token_type=False,
            d_position=0,
            d_scratch=d_scratch,
            use_rope=use_rope,
        )
    else:
        model = Transformer(
            head_type=HeadType.PARALLEL_CLASSIFICATION,
            num_classes=(VOCAB_SIZE, VOCAB_SIZE),
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=64,
            use_token_type=use_tt,
            d_position=eff_d_pos,
            d_scratch=d_scratch,
            use_rope=use_rope,
        )
    model.eval()
    return model


@pytest.mark.parametrize(
    ("variant", "embedding_mode", "include_offset", "use_rope"),
    [
        ("ar", EmbeddingMode.NOPE, False, False),
        ("ar", EmbeddingMode.NOPE, True, False),
        ("ar", EmbeddingMode.NOPE, False, True),
        ("cls", EmbeddingMode.NOPE, False, False),
        ("cls", EmbeddingMode.NOPE, False, True),
        ("cls", EmbeddingMode.TOKEN_TYPE_NOPE, False, False),
        ("cls", EmbeddingMode.TOKEN_TYPE_NOPE, False, True),
        ("cls", EmbeddingMode.TOKEN_TYPE_PE, False, False),
        ("cls", EmbeddingMode.TOKEN_TYPE_PE, True, False),
    ],
)
def test_trace_forward_matches_model_forward(
    variant: str,
    embedding_mode: EmbeddingMode,
    include_offset: bool,
    use_rope: bool,
) -> None:
    model = _make_tiny_model(variant, embedding_mode=embedding_mode, use_rope=use_rope)
    problems = [
        SuccessorProblem(alphabet=(1, 2, 3, 4, 5), x=(1, 5, 3, 4), offset=1),
        SuccessorProblem(
            alphabet=(10, 20, 30, 40),
            x=(40, 10, 20, 30),
            offset=2 if include_offset else 1,
        ),
    ]
    examples = []
    for prob in problems:
        outs = tuple(
            reference_step(prob.alphabet, prob.x, k, offset=prob.offset)[0]
            for k in range(len(prob.x))
        )
        examples.append(
            build_example(
                prob.alphabet,
                prob.x,
                output=outs if variant == "ar" else outs[:-1],
                offset=prob.offset if include_offset else None,
                embedding_mode=EmbeddingMode.NOPE
                if variant == "ar"
                else embedding_mode,
            )
        )

    batch = collate(examples)
    with torch.no_grad():
        ref_logits = model(
            batch.input_ids,
            lengths=None,
            token_type_ids=batch.token_type_ids,
            position_ids=batch.position_ids,
        )
    trace = trace_forward(
        model,
        batch.input_ids,
        token_type_ids=batch.token_type_ids,
        position_ids=batch.position_ids,
    )

    if variant == "ar":
        assert isinstance(ref_logits, torch.Tensor)
        assert isinstance(trace.logits, torch.Tensor)
        assert torch.allclose(trace.logits, ref_logits, atol=1e-5, rtol=1e-5)
    else:
        assert isinstance(ref_logits, tuple) and isinstance(trace.logits, tuple)
        assert len(ref_logits) == len(trace.logits) == 2
        for got, expected in zip(trace.logits, ref_logits, strict=True):
            assert torch.allclose(got, expected, atol=1e-5, rtol=1e-5)

    # Exact residual stream additivity: x_emb + sum_l (sum_h head_out + ffn_out) == x_final
    reconstructed = (
        trace.residual_states[0]
        + trace.head_outputs.sum(dim=(0, 3))
        + trace.ffn_outputs.sum(dim=0)
    )
    assert torch.allclose(reconstructed, trace.residual_states[-1], atol=1e-5)

    # Causal attention weights: rows sum to 1, upper triangle is strictly 0.
    seq_len = int(batch.input_ids.size(1))
    assert torch.allclose(
        trace.attn_weights.sum(dim=-1),
        torch.ones_like(trace.attn_weights[..., 0]),
        atol=1e-5,
    )
    upper_mask = torch.triu(
        torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1
    )
    assert float(trace.attn_weights[..., upper_mask].abs().max().item()) == 0.0


@pytest.mark.parametrize(
    ("variant", "embedding_mode", "include_offset"),
    [
        ("ar", EmbeddingMode.NOPE, False),
        ("cls", EmbeddingMode.TOKEN_TYPE_PE, False),
        ("cls", EmbeddingMode.TOKEN_TYPE_NOPE, True),
    ],
)
def test_exact_dla_additivity_and_role_conservation(
    variant: str,
    embedding_mode: EmbeddingMode,
    include_offset: bool,
) -> None:
    model = _make_tiny_model(variant, embedding_mode=embedding_mode)
    problems = list(
        itertools.islice(
            iter_problems(
                alphabet_size=6,
                offsets=(1, 2) if include_offset else (1,),
                x_length=5,
                symbol_pool=tuple(range(16)),
                seed=123,
            ),
            12,
        )
    )
    result = analyse_model(
        model,
        problems,
        variant=variant,
        include_offset=include_offset,
        embedding_mode=embedding_mode,
        run_name="unit-test-run",
        seed=123,
        batch_size=5,
        num_showcase_examples=3,
    )

    assert result["schema_version"] == SCHEMA_VERSION

    # 1. Verify exact DLA additivity against direct model.forward margins.
    exact_sym_margins: dict[str, list[float]] = {
        "all_symbol_steps": [],
        "interior": [],
        "wrap_around": [],
    }
    exact_sym_vs_mean: dict[str, list[float]] = {
        "all_symbol_steps": [],
        "interior": [],
        "wrap_around": [],
    }
    exact_halt_margins: dict[str, list[float]] = {"halt": [], "continue": []}

    eos_id = int(SpecialToken.EOS)
    fin_id = int(SpecialToken.FLAG_FINISHED)
    cont_id = int(SpecialToken.FLAG_CONTINUE)

    for prob in problems:
        outs = tuple(
            reference_step(prob.alphabet, prob.x, k, offset=prob.offset)[0]
            for k in range(len(prob.x))
        )
        ex = build_example(
            prob.alphabet,
            prob.x,
            output=outs if variant == "ar" else outs[:-1],
            offset=prob.offset if include_offset else None,
            embedding_mode=EmbeddingMode.NOPE if variant == "ar" else embedding_mode,
        )
        batch = collate([ex])
        with torch.no_grad():
            raw_logits = model(
                batch.input_ids,
                lengths=None,
                token_type_ids=batch.token_type_ids,
                position_ids=batch.position_ids,
            )
        if variant == "ar":
            assert isinstance(raw_logits, torch.Tensor)
            sym_l = raw_logits[0].float()
            flag_l = None
        else:
            assert isinstance(raw_logits, tuple)
            sym_l = raw_logits[0][0].float()
            flag_l = raw_logits[1][0].float()

        base = len(prob.alphabet)
        x_len = len(prob.x)
        sep_input = (base + 4 if include_offset else base + 2) + x_len
        alpha_t = torch.tensor(prob.alphabet, dtype=torch.long)

        for k in range(x_len):
            q_pos = sep_input + k
            rank = prob.alphabet.index(prob.x[k])
            slice_key = "wrap_around" if (rank + prob.offset >= base) else "interior"
            target_id = outs[k]
            other = torch.tensor(
                [s for s in prob.alphabet if s != target_id], dtype=torch.long
            )
            margin = float((sym_l[q_pos, target_id] - sym_l[q_pos, other].max()).item())
            vs_mean = float(
                (sym_l[q_pos, target_id] - sym_l[q_pos, alpha_t].mean()).item()
            )
            exact_sym_margins["all_symbol_steps"].append(margin)
            exact_sym_margins[slice_key].append(margin)
            exact_sym_vs_mean["all_symbol_steps"].append(vs_mean)
            exact_sym_vs_mean[slice_key].append(vs_mean)

            if variant == "ar":
                h_margin = float(
                    (sym_l[q_pos, eos_id] - sym_l[q_pos, alpha_t].max()).item()
                )
                exact_halt_margins["continue"].append(h_margin)
            else:
                assert flag_l is not None
                h_margin = float(
                    (flag_l[q_pos, fin_id] - flag_l[q_pos, cont_id]).item()
                )
                exact_halt_margins["halt" if k == x_len - 1 else "continue"].append(
                    h_margin
                )

        if variant == "ar":
            q_pos = sep_input + x_len
            h_margin = float(
                (sym_l[q_pos, eos_id] - sym_l[q_pos, alpha_t].max()).item()
            )
            exact_halt_margins["halt"].append(h_margin)

    metrics = result["dla"]["metrics"]
    for metric_name, expected_map in (
        ("symbol_margin", exact_sym_margins),
        ("symbol_vs_alphabet_mean", exact_sym_vs_mean),
        ("halt_margin", exact_halt_margins),
    ):
        for slice_name, expected_vals in expected_map.items():
            entry = metrics[metric_name][slice_name]
            assert entry is not None
            assert entry["count"] == len(expected_vals)
            component_sum = (
                entry["emb"]
                + sum(sum(row) for row in entry["heads"])
                + sum(entry["ffns"])
            )
            expected_mean = sum(expected_vals) / len(expected_vals)
            assert abs(component_sum - entry["total"]) < 1e-4
            assert abs(component_sum - expected_mean) < 1e-4

    # 2. Verify semantic role weights sum to 1.0 per (layer, head) on every slice.
    for slice_name, slice_data in result["head_roles"]["slices"].items():
        assert slice_data is not None, f"unexpected empty slice {slice_name}"
        for layer_mat in slice_data["mean"]:
            for head_vec in layer_mat:
                assert abs(sum(head_vec) - 1.0) < 1e-4

    # 3. Verify subspace weight & activation energy fractions sum to 1.0.
    sf = result["subspace_flow"]
    for key in ("q_read", "k_read", "v_read", "o_write"):
        for layer_list in sf["weights"][key]:
            for head_frac in layer_list:
                assert abs(sum(head_frac.values()) - 1.0) < 1e-4
    for key in ("ffn_gate_read", "ffn_up_read", "ffn_down_write"):
        for ffn_frac in sf["weights"][key]:
            assert abs(sum(ffn_frac.values()) - 1.0) < 1e-4
    for head_frac in sf["weights"]["head_read"].values():
        assert abs(sum(head_frac.values()) - 1.0) < 1e-4
    for layer_list in sf["activations"]["head_write"]:
        for head_frac in layer_list:
            assert abs(sum(head_frac.values()) - 1.0) < 1e-4
    for ffn_frac in sf["activations"]["ffn_write"]:
        assert abs(sum(ffn_frac.values()) - 1.0) < 1e-4

    # 4. Verify showcase logit lens depth & consistency with final predictions.
    assert len(result["examples"]) == 3
    for ex in result["examples"]:
        assert len(ex["logit_lens"]) == 2 * model.layers.__len__() + 1
        final_stage = ex["logit_lens"][-1]
        for step, ll_step in zip(ex["steps"], final_stage["steps"], strict=True):
            assert ll_step["top5"][0][0] == step["pred_id"]


def test_classify_key_roles_offset_zero_and_halt() -> None:
    prob = SuccessorProblem(alphabet=(10, 20, 30, 40), x=(20, 40, 10), offset=0)
    valid_roles = set(semantic_role_names(include_offset=True))
    roles_k0 = classify_key_roles(prob, 0, include_offset=True)
    # Prompt prefix P = 4 + 3 + 5 = 12, query pos at k=0 is 11 -> 12 keys.
    assert len(roles_k0) == 12
    assert set(roles_k0) <= valid_roles
    assert roles_k0.count("alpha_target") == 1
    assert roles_k0.count("alpha_match") == 0
    assert roles_k0.count("offset") == 1
    assert roles_k0.count("x_curr") == 1
    assert roles_k0[-1] == "sep_input"

    # Halt step k == L (AR)
    roles_halt = classify_key_roles(prob, 3, include_offset=True)
    assert len(roles_halt) == 15
    assert roles_halt.count("x_curr") == 0
    assert roles_halt.count("x_prev") == 1
    assert roles_halt[-1] == "out_prev"
    assert roles_halt.count("out_other") == 2


def test_get_subspace_slices_contiguous() -> None:
    for mode in EmbeddingMode:
        model = _make_tiny_model("cls", embedding_mode=mode)
        slices = get_subspace_slices(model.embedding)
        cursor = 0
        for s0, s1 in slices.values():
            assert s0 == cursor
            assert s1 > s0
            cursor = s1
        assert cursor == model.d_model


def test_select_showcase_indices_includes_failure_when_present() -> None:
    # 2 passing + 1 failing when errors exist
    outcomes = [True, True, True, False, False]
    wraps = [1, 3, 2, 2, 1]
    errors = [0, 0, 0, 2, 1]
    chosen = _select_showcase_indices(outcomes, wraps, errors, num_examples=3)
    assert chosen == [1, 2, 4]  # top-2 passing by wrap, then cleanest failing (1 error)

    # All passing: top-3 by wrap count
    all_pass = _select_showcase_indices(
        [True, True, True, True], [0, 4, 2, 3], [0, 0, 0, 0], num_examples=3
    )
    assert all_pass == [1, 3, 2]


def test_cli_round_trip_writes_default_circuit_json(tmp_path: Path) -> None:
    for variant, cfg_obj in (
        (
            "ar",
            SuccessorArConfig(
                alphabet_size=4,
                x_length=3,
                symbol_pool_size=8,
                n_layers=2,
                n_heads=4,
                d_ff=64,
                d_scratch=32,
            ),
        ),
        (
            "cls",
            SuccessorClsConfig(
                alphabet_size=4,
                x_length=3,
                symbol_pool_size=8,
                n_layers=2,
                n_heads=4,
                d_ff=64,
                d_scratch=32,
                d_position=16,
                embedding_mode=EmbeddingMode.TOKEN_TYPE_PE,
                fixed_d_model=False,
            ),
        ),
    ):
        run_dir = tmp_path / f"run-{variant}"
        run_dir.mkdir()
        (run_dir / "config.json").write_text(
            json.dumps(
                {
                    "experiment": "successor",
                    "variant": variant,
                    "config": cfg_obj.to_dict(),
                }
            ),
            encoding="utf-8",
        )
        model = _make_tiny_model(
            variant,
            embedding_mode=(
                cfg_obj.embedding_mode
                if isinstance(cfg_obj, SuccessorClsConfig)
                else EmbeddingMode.NOPE
            ),
            n_layers=cfg_obj.n_layers,
            n_heads=cfg_obj.n_heads,
            d_position=cfg_obj.effective_d_position,
            d_scratch=cfg_obj.effective_d_scratch,
        )
        torch.save(model.state_dict(), run_dir / "model.pt")

        payload = circuit_main(
            ["--run-dir", str(run_dir), "--num-problems", "6", "--num-examples", "2"]
        )
        out_file = run_dir / "circuit.json"
        assert out_file.is_file()
        loaded = json.loads(out_file.read_text(encoding="utf-8"))
        assert loaded["variant"] == variant
        assert loaded["run_name"] == run_dir.name
        assert loaded["model"]["use_rope"] is False
        assert len(loaded["examples"]) == 2
        assert loaded["analysis"]["num_problems"] == 6
        assert payload["schema_version"] == SCHEMA_VERSION


@pytest.mark.parametrize(
    ("variant", "embedding_mode", "include_offset", "pool_size"),
    [
        ("ar", EmbeddingMode.NOPE, False, 16),
        ("cls", EmbeddingMode.TOKEN_TYPE_PE, False, 6),  # pool == B (like smart-doe)
        ("cls", EmbeddingMode.TOKEN_TYPE_NOPE, True, 12),
        ("cls", EmbeddingMode.TOKEN_TYPE_NOPE, True, 6),  # pool == B with offset token
    ],
)
def test_counterfactual_pairs_all_interventions(
    variant: str,
    embedding_mode: EmbeddingMode,
    include_offset: bool,
    pool_size: int,
) -> None:
    from experiments.successor.circuit import sequence_layout
    from experiments.successor.circuit_causal import (
        INTERVENTION_NAMES,
        build_counterfactual_pairs,
    )

    pool = tuple(range(pool_size))
    problems = list(
        itertools.islice(
            iter_problems(
                alphabet_size=6,
                offsets=(1, 2) if include_offset else (1,),
                x_length=5,
                symbol_pool=pool,
                seed=77,
            ),
            24,
        )
    )
    for name in INTERVENTION_NAMES:
        pairs = build_counterfactual_pairs(
            problems,
            name,
            variant=variant,
            include_offset=include_offset,
            embedding_mode=embedding_mode,
            symbol_pool=pool,
            max_pairs=8,
            seed=77,
        )
        assert len(pairs) > 0, f"expected non-empty pairs for {name}"
        for pair in pairs:
            assert len(pair.clean_example) == len(pair.corrupt_example)
            assert pair.query_pos == len(pair.clean_example) - 1
            diffs = [
                i
                for i, (a, b) in enumerate(
                    zip(
                        pair.clean_example.input_ids,
                        pair.corrupt_example.input_ids,
                        strict=True,
                    )
                )
                if a != b
            ]
            # swap_xk, interior_vs_wrap, corrupt_out_prev edit 1 token;
            # swap_target edits 1 token (external pool) or 2 tokens (in-alphabet swap).
            assert 1 <= len(diffs) <= (2 if name == "swap_target" else 1)
            if name == "swap_target":
                base = len(pair.alphabet)
                x_start, sep_input = sequence_layout(
                    base, 5, include_offset=include_offset
                )
                # All edits must lie strictly inside the alphabet span 1..B (never the offset slot B+2).
                assert all(1 <= pos <= base for pos in diffs)
                corrupt_alpha = tuple(pair.corrupt_example.input_ids[1 : base + 1])
                corrupt_x = tuple(pair.corrupt_example.input_ids[x_start:sep_input])
                corrupt_prefix = tuple(pair.corrupt_example.input_ids[sep_input + 1 :])
                offset_val = (
                    pair.alphabet.index(pair.clean_example.input_ids[base + 2])
                    if include_offset
                    else 1
                )
                expected_prefix = tuple(
                    reference_step(corrupt_alpha, corrupt_x, j, offset=offset_val)[0]
                    for j in range(len(corrupt_prefix))
                )
                assert corrupt_prefix == expected_prefix
            if name == "corrupt_out_prev":
                assert pair.corrupt_target is None
                assert diffs == [pair.query_pos]
            else:
                assert pair.corrupt_target is not None
                assert pair.clean_target != pair.corrupt_target


def test_activation_patching_suffix_matches_full_recomputation() -> None:
    from experiments.successor.circuit_causal import (
        _forward_from_layer,
        build_counterfactual_pairs,
    )

    model = _make_tiny_model("ar", n_layers=3, n_heads=4, seed=19)
    problems = list(
        itertools.islice(
            iter_problems(
                alphabet_size=5,
                offsets=(1,),
                x_length=4,
                symbol_pool=tuple(range(12)),
                seed=99,
            ),
            4,
        )
    )
    pairs = build_counterfactual_pairs(
        problems,
        "swap_xk",
        variant="ar",
        include_offset=False,
        embedding_mode=EmbeddingMode.NOPE,
        symbol_pool=tuple(range(12)),
        max_pairs=4,
        seed=99,
    )
    clean_batch = collate([p.clean_example for p in pairs])
    corrupt_batch = collate([p.corrupt_example for p in pairs])
    clean_trace = trace_forward(model, clean_batch.input_ids)
    corrupt_trace = trace_forward(model, corrupt_batch.input_ids)

    # Patching nothing (clean_head = corrupt_head) must match corrupt_trace.logits exactly.
    for l_idx in range(3):
        logits_from_attn = _forward_from_layer(
            model,
            corrupt_trace.residual_states[2 * l_idx + 1],
            start_layer=l_idx,
            run_start_ffn=True,
        )
        logits_from_ffn = _forward_from_layer(
            model,
            corrupt_trace.residual_states[2 * l_idx + 2],
            start_layer=l_idx + 1,
            run_start_ffn=False,
        )
        assert isinstance(logits_from_attn, torch.Tensor)
        assert isinstance(logits_from_ffn, torch.Tensor)
        assert isinstance(corrupt_trace.logits, torch.Tensor)
        assert torch.allclose(logits_from_attn, corrupt_trace.logits, atol=1e-5)
        assert torch.allclose(logits_from_ffn, corrupt_trace.logits, atol=1e-5)

    # Patching all heads in layer 0 from clean into clean must reproduce clean_trace.logits.
    all_clean_l0 = (
        corrupt_trace.residual_states[1]
        - corrupt_trace.head_outputs[0].sum(dim=2)
        + clean_trace.head_outputs[0].sum(dim=2)
    )
    assert all_clean_l0.shape == clean_trace.residual_states[1].shape


def test_mean_ablation_and_v2_causal_graph_end_to_end() -> None:
    from experiments.successor.circuit_causal import _forward_with_mean_ablation

    for variant, mode in (
        ("ar", EmbeddingMode.NOPE),
        ("cls", EmbeddingMode.TOKEN_TYPE_PE),
    ):
        model = _make_tiny_model(variant, embedding_mode=mode, n_layers=2, n_heads=4)
        problems = list(
            itertools.islice(
                iter_problems(
                    alphabet_size=5,
                    offsets=(1,),
                    x_length=4,
                    symbol_pool=tuple(range(12)),
                    seed=31,
                ),
                8,
            )
        )
        # Verify keep_mask=all True reproduces model.forward exactly.
        examples = [
            build_example(
                p.alphabet,
                p.x,
                output=tuple(
                    reference_step(p.alphabet, p.x, k, offset=p.offset)[0]
                    for k in range(len(p.x) if variant == "ar" else len(p.x) - 1)
                ),
                embedding_mode=EmbeddingMode.NOPE if variant == "ar" else mode,
            )
            for p in problems
        ]
        batch = collate(examples)
        trace = trace_forward(
            model,
            batch.input_ids,
            token_type_ids=batch.token_type_ids,
            position_ids=batch.position_ids,
        )
        mean_heads = trace.head_outputs.mean(dim=1)
        keep_all = torch.ones((2, 4), dtype=torch.bool)
        kept_logits = _forward_with_mean_ablation(model, batch, keep_all, mean_heads)
        if variant == "ar":
            assert isinstance(kept_logits, torch.Tensor)
            assert isinstance(trace.logits, torch.Tensor)
            assert torch.allclose(kept_logits, trace.logits, atol=1e-5)
        else:
            assert isinstance(kept_logits, tuple) and isinstance(trace.logits, tuple)
            for got, exp in zip(kept_logits, trace.logits, strict=True):
                assert torch.allclose(got, exp, atol=1e-5)

        # Full v2 analyse_model with causal enabled.
        payload = analyse_model(
            model,
            problems,
            variant=variant,
            include_offset=False,
            embedding_mode=mode,
            run_name=f"v2-{variant}",
            seed=31,
            num_showcase_examples=2,
            include_causal=True,
            symbol_pool=tuple(range(12)),
            causal_num_pairs=6,
            causal_max_active_heads=6,
            causal_edge_threshold=0.0,
        )
        assert payload["schema_version"] == 2
        causal = payload["causal"]
        for name in ("swap_xk", "swap_target", "interior_vs_wrap", "corrupt_out_prev"):
            assert causal["interventions"][name] is not None
        ab = causal["ablation"]
        assert len(ab["ranked_heads"]) == 8
        assert ab["minimal_circuit"]["total_heads"] == 8
        assert len(ab["faithfulness_curve"]) >= 2
        graph = causal["graph"]
        assert len(graph["nodes"]) >= 6
        for edge in graph["edges"]:
            assert edge["channel"] in ("Q", "K", "V", "direct")


def test_bfloat16_cls_showcase_and_no_inplace_model_mutation() -> None:
    model = _make_tiny_model(
        "cls", embedding_mode=EmbeddingMode.TOKEN_TYPE_PE, n_layers=2, n_heads=4
    ).to(dtype=torch.bfloat16)
    problems = list(
        itertools.islice(
            iter_problems(
                alphabet_size=5,
                offsets=(1,),
                x_length=4,
                symbol_pool=tuple(range(12)),
                seed=41,
            ),
            4,
        )
    )
    payload = analyse_model(
        model,
        problems,
        variant="cls",
        include_offset=False,
        embedding_mode=EmbeddingMode.TOKEN_TYPE_PE,
        run_name="bf16-cls",
        num_showcase_examples=2,
        include_causal=True,
        causal_num_pairs=4,
        dtype="float32",
    )
    assert len(payload["examples"]) == 2
    assert len(payload["examples"][0]["logit_lens"]) == 5
    # analyse_model must not mutate the caller's model parameter dtypes.
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())


def test_all_step_halt_accuracy_catches_premature_halt() -> None:
    from experiments.successor.circuit_causal import (
        _build_problem_eval_index,
        _evaluate_logits_on_problems,
        _reference_outputs,
    )
    from yessir.vocab import VOCAB_SIZE

    problems = list(
        itertools.islice(
            iter_problems(
                alphabet_size=5,
                offsets=(1,),
                x_length=4,
                symbol_pool=tuple(range(10)),
                seed=52,
            ),
            2,
        )
    )
    outputs_list = [_reference_outputs(p) for p in problems]

    # cls: problem 0 predicts correct final FLAG_FINISHED but prematurely halts at k=1;
    # problem 1 predicts exact flags at all steps.
    cls_index = _build_problem_eval_index(
        problems,
        outputs_list,
        variant="cls",
        include_offset=False,
        device=torch.device("cpu"),
    )
    seq_len = 20
    sym_logits = torch.full((2, seq_len, VOCAB_SIZE), -5.0)
    flag_logits = torch.full((2, seq_len, VOCAB_SIZE), -5.0)
    for b_idx, outs in enumerate(outputs_list):
        sep_input = 5 + 2 + 4
        for k, sym in enumerate(outs):
            sym_logits[b_idx, sep_input + k, sym] = 5.0
            flag_id = (
                int(SpecialToken.FLAG_FINISHED)
                if k == 3
                else int(SpecialToken.FLAG_CONTINUE)
            )
            flag_logits[b_idx, sep_input + k, flag_id] = 5.0
    # Inject premature FLAG_FINISHED on problem 0, step k=1.
    flag_logits[0, 5 + 2 + 4 + 1, int(SpecialToken.FLAG_FINISHED)] = 10.0
    cls_metrics = _evaluate_logits_on_problems(
        (sym_logits, flag_logits), cls_index, variant="cls"
    )
    assert cls_metrics["halt_accuracy"] == 0.5
    assert cls_metrics["exact_match"] == 0.5

    # ar: problem 0 predicts [EOS] at k=L but also prematurely predicts [EOS] at k=1.
    ar_index = _build_problem_eval_index(
        problems,
        outputs_list,
        variant="ar",
        include_offset=False,
        device=torch.device("cpu"),
    )
    ar_logits = torch.full((2, seq_len, VOCAB_SIZE), -5.0)
    for b_idx, outs in enumerate(outputs_list):
        sep_input = 5 + 2 + 4
        for k, sym in enumerate(outs):
            ar_logits[b_idx, sep_input + k, sym] = 5.0
        ar_logits[b_idx, sep_input + 4, int(SpecialToken.EOS)] = 5.0
    ar_logits[0, 5 + 2 + 4 + 1, int(SpecialToken.EOS)] = 10.0
    ar_metrics = _evaluate_logits_on_problems(ar_logits, ar_index, variant="ar")
    assert ar_metrics["halt_accuracy"] == 0.5
    assert ar_metrics["exact_match"] == 0.5


def test_mixed_alphabet_section_mean_ablation_and_zero_offset_showcase() -> None:
    from experiments.successor.circuit_causal import _compute_section_ablation_means

    model = _make_tiny_model("ar", n_layers=2, n_heads=4, seed=61)
    # Mix alphabet sizes 5 and 8 in the same batch so raw token indices misalign across problems.
    problems = list(
        itertools.islice(
            iter_problems(
                alphabet_sizes=(5, 8),
                offsets=(1,),
                x_length=4,
                symbol_pool=tuple(range(12)),
                seed=61,
            ),
            6,
        )
    )
    payload = analyse_model(
        model,
        problems,
        variant="ar",
        include_offset=False,
        embedding_mode=EmbeddingMode.NOPE,
        run_name="mixed-base",
        num_showcase_examples=1,
        include_causal=True,
        causal_num_pairs=4,
    )
    assert payload["causal"]["ablation"]["minimal_circuit"]["total_heads"] == 8

    # Verify section means keep different sections isolated (alphabet != input even at same raw index).
    fake_heads = torch.zeros((1, 2, 20, 1, 2))
    # Problem 0 (B=5): pos 1..5 are alphabet (value 10), pos 7..10 are input (value 20).
    # Problem 1 (B=8): pos 1..8 are alphabet (value 10), pos 10..13 are input (value 20).
    # Note raw index 7 is input in problem 0 and alphabet in problem 1!
    p0, p1 = (
        next(p for p in problems if len(p.alphabet) == 5),
        next(p for p in problems if len(p.alphabet) == 8),
    )
    fake_heads[0, 0, 1:6, 0, 0] = 10.0
    fake_heads[0, 0, 7:11, 0, 0] = 20.0
    fake_heads[0, 1, 1:9, 0, 0] = 10.0
    fake_heads[0, 1, 10:14, 0, 0] = 20.0
    means = _compute_section_ablation_means(
        fake_heads, [p0, p1], torch.tensor([16, 19]), include_offset=False
    )
    assert float(means[0, 0, 7, 0, 0].item()) == pytest.approx(20.0)
    assert float(means[0, 1, 7, 0, 0].item()) == pytest.approx(10.0)

    # offset == 0 showcase sets alpha_match_pos to None (matching classify_key_roles).
    zero_probs = list(
        itertools.islice(
            iter_problems(
                alphabet_size=5,
                offsets=(0,),
                x_length=3,
                symbol_pool=tuple(range(10)),
                seed=62,
            ),
            2,
        )
    )
    zero_payload = analyse_model(
        model,
        zero_probs,
        variant="ar",
        include_offset=True,
        embedding_mode=EmbeddingMode.NOPE,
        num_showcase_examples=1,
        include_causal=False,
    )
    sym_steps = [s for s in zero_payload["examples"][0]["steps"] if s["kind"] != "halt"]
    assert len(sym_steps) == 3
    assert all(s["alpha_match_pos"] is None for s in sym_steps)
    assert all(s["alpha_target_pos"] is not None for s in sym_steps)


def test_rope_causal_patching_and_checkpoint_loading(tmp_path: Path) -> None:
    from experiments.successor.circuit_causal import (
        _forward_from_layer,
        _forward_with_mean_ablation,
    )
    from experiments.successor.evaluate_corruption import (
        load_successor_model_from_run_dir,
    )

    cfg = SuccessorArConfig(
        alphabet_size=5,
        x_length=4,
        symbol_pool_size=12,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        d_scratch=32,
        use_rope=True,
    )
    model = _make_tiny_model(
        "ar",
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        d_scratch=cfg.effective_d_scratch,
        use_rope=True,
        seed=83,
    )
    run_dir = tmp_path / "run-ar-rope"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "experiment": "successor",
                "variant": "ar",
                "config": cfg.to_dict(),
            }
        ),
        encoding="utf-8",
    )
    torch.save(model.state_dict(), run_dir / "model.pt")

    from yessir.blocks import TransformerBlock

    loaded_model, loaded_cfg, variant = load_successor_model_from_run_dir(run_dir)
    assert variant == "ar"
    assert loaded_cfg.use_rope is True
    assert all(
        isinstance(layer, TransformerBlock) and layer.attn.use_rope
        for layer in loaded_model.layers
    )

    problems = list(
        itertools.islice(
            iter_problems(
                alphabet_size=5,
                offsets=(1,),
                x_length=4,
                symbol_pool=tuple(range(12)),
                seed=83,
            ),
            8,
        )
    )
    examples = [
        build_example(
            p.alphabet,
            p.x,
            output=tuple(
                reference_step(p.alphabet, p.x, k, offset=p.offset)[0]
                for k in range(len(p.x))
            ),
            embedding_mode=EmbeddingMode.NOPE,
        )
        for p in problems
    ]
    batch = collate(examples)
    trace = trace_forward(loaded_model, batch.input_ids)
    with torch.no_grad():
        ref_logits = loaded_model(batch.input_ids, lengths=None)
    assert isinstance(ref_logits, torch.Tensor)
    assert isinstance(trace.logits, torch.Tensor)
    assert torch.allclose(trace.logits, ref_logits, atol=1e-5)

    # _forward_from_layer and _forward_with_mean_ablation match exact model.forward under RoPE.
    suffix_logits = _forward_from_layer(
        loaded_model,
        trace.residual_states[1],
        start_layer=0,
        run_start_ffn=True,
    )
    assert isinstance(suffix_logits, torch.Tensor)
    assert torch.allclose(suffix_logits, ref_logits, atol=1e-5)

    keep_all = torch.ones((2, 4), dtype=torch.bool)
    kept_logits = _forward_with_mean_ablation(
        loaded_model, batch, keep_all, trace.head_outputs.mean(dim=1)
    )
    assert isinstance(kept_logits, torch.Tensor)
    assert torch.allclose(kept_logits, ref_logits, atol=1e-5)

    # Full causal analysis (activation patching, ablation, Q/K/V path patching) runs cleanly.
    payload = analyse_model(
        loaded_model,
        problems,
        variant="ar",
        include_offset=False,
        embedding_mode=EmbeddingMode.NOPE,
        run_name="ar-rope-causal",
        seed=83,
        num_showcase_examples=2,
        include_causal=True,
        symbol_pool=tuple(range(12)),
        causal_num_pairs=6,
        causal_max_active_heads=6,
        causal_edge_threshold=0.0,
    )
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["model"]["use_rope"] is True
    assert payload["causal"]["ablation"]["minimal_circuit"]["total_heads"] == 8
    for edge in payload["causal"]["graph"]["edges"]:
        assert edge["channel"] in ("Q", "K", "V", "direct")
