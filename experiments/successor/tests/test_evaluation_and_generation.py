"""Tests for `experiments/successor/variants/*/generation.py` and `experiments/successor/variants/*/evaluation.py`."""

import itertools
from collections.abc import Sequence

import pytest
import torch

from experiments.successor.inputs import EmbeddingMode, build_example
from experiments.successor.reference import reference_step
from experiments.successor.variants.ar.dataset import SuccessorArDataset
from experiments.successor.variants.ar.evaluation import evaluate_ar
from experiments.successor.variants.ar.generation import greedy_generate_ar
from experiments.successor.variants.cls.dataset import SuccessorClsDataset
from experiments.successor.variants.cls.evaluation import evaluate_cls
from experiments.successor.variants.cls.generation import greedy_generate_cls
from yessir.dataset import IGNORE_INDEX, LabelledExample
from yessir.example import Example
from yessir.heads import HeadType
from yessir.model import Transformer
from yessir.special_tokens import SpecialToken
from yessir.training import seed_everything
from yessir.vocab import VOCAB_SIZE, Token


def _parse_example_input_ids(
    seq: Sequence[Token],
) -> tuple[tuple[Token, ...], tuple[Token, ...], tuple[Token, ...]]:
    """Extract `(alphabet, x, output)` from a shared `successor` `input_ids` sequence."""
    sep_indices = [i for i, tok in enumerate(seq) if tok == SpecialToken.SEP]
    alphabet = tuple(seq[1 : sep_indices[0]])
    x = tuple(seq[sep_indices[0] + 1 : sep_indices[1]])
    output = tuple(seq[sep_indices[1] + 1 :])
    return alphabet, x, output


class _ScriptedModel:
    """Fake model returning scripted `(o_k, flag_k)` argmax predictions per step and recording inputs."""

    def __init__(self, scripted_steps: Sequence[Sequence[Token]]) -> None:
        self._steps = [tuple(step) for step in scripted_steps]
        self._cursor = 0
        self.training = True
        self.device = torch.device("cpu")
        self.seen_examples: list[Example] = []

    def eval(self) -> "_ScriptedModel":
        self.training = False
        return self

    def __call__(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len = input_ids.shape
        if lengths is None:
            logits_o = torch.zeros(batch_size, seq_len, VOCAB_SIZE)
            logits_f = torch.zeros(batch_size, seq_len, VOCAB_SIZE)
            for b in range(batch_size):
                seq = input_ids[b].tolist()
                alphabet, x, _ = _parse_example_input_ids(seq)
                prefix_len = 1 + len(alphabet) + 1 + len(x) + 1
                for k in range(len(x)):
                    o_k, flag_k = self._steps[self._cursor]
                    self._cursor += 1
                    logits_o[b, prefix_len - 1 + k, o_k] = 10.0
                    logits_f[b, prefix_len - 1 + k, flag_k] = 10.0
            return logits_o, logits_f

        logits_o = torch.zeros(batch_size, VOCAB_SIZE)
        logits_f = torch.zeros(batch_size, VOCAB_SIZE)

        for b in range(batch_size):
            n = int(lengths[b].item())
            self.seen_examples.append(
                Example(
                    input_ids=tuple(input_ids[b, :n].tolist()),
                    token_type_ids=(
                        tuple(token_type_ids[b, :n].tolist())
                        if token_type_ids is not None
                        else None
                    ),
                    position_ids=(
                        tuple(position_ids[b, :n].tolist())
                        if position_ids is not None
                        else None
                    ),
                )
            )
            o_k, flag_k = self._steps[self._cursor]
            self._cursor += 1
            logits_o[b, o_k] = 10.0
            logits_f[b, flag_k] = 10.0

        return logits_o, logits_f


class _WrapBlindModel:
    """Causal fake model that follows `reference_step` at query position `P - 1 + k`
    except when `x_k` is the last alphabet symbol (`alphabet[-1]`) or when the prefix
    `output[:k]` already contains a wrong symbol."""

    def __init__(self) -> None:
        self.training = True
        self.device = torch.device("cpu")

    def eval(self) -> "_WrapBlindModel":
        self.training = False
        return self

    def __call__(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len = input_ids.shape
        if lengths is None:
            logits_o = torch.zeros(batch_size, seq_len, VOCAB_SIZE)
            logits_f = torch.zeros(batch_size, seq_len, VOCAB_SIZE)
            for b in range(batch_size):
                seq = input_ids[b].tolist()
                alphabet, x, _ = _parse_example_input_ids(seq)
                prefix_len = 1 + len(alphabet) + 1 + len(x) + 1
                for k in range(len(x)):
                    o_k, flag_k = reference_step(alphabet, x, k)
                    ref_history = tuple(
                        reference_step(alphabet, x, j)[0] for j in range(k)
                    )
                    seen_history = tuple(seq[prefix_len : prefix_len + k])
                    if x[k] == alphabet[-1] or seen_history != ref_history:
                        o_k = alphabet[1]
                    logits_o[b, prefix_len - 1 + k, o_k] = 10.0
                    logits_f[b, prefix_len - 1 + k, int(flag_k)] = 10.0
            return logits_o, logits_f

        logits_o = torch.zeros(batch_size, VOCAB_SIZE)
        logits_f = torch.zeros(batch_size, VOCAB_SIZE)

        for b in range(batch_size):
            seq = input_ids[b, : int(lengths[b].item())].tolist()
            alphabet, x, output = _parse_example_input_ids(seq)
            k = len(output)

            o_k, flag_k = reference_step(alphabet, x, k)
            ref_history = tuple(reference_step(alphabet, x, j)[0] for j in range(k))

            # Fail whenever x_k wraps around (x_k == alphabet[-1]) or prior history is already wrong
            if x[k] == alphabet[-1] or output != ref_history:
                o_k = alphabet[1]

            logits_o[b, o_k] = 10.0
            logits_f[b, int(flag_k)] = 10.0

        return logits_o, logits_f


def test_greedy_generate_cls_feeds_back_models_own_generated_outputs():
    alphabet = b"0123"
    x = b"130"
    # Ground-truth o_0 is '2' and o_1 is '0'; script wrong symbols '3' then '1'
    # so the model's history diverges from the reference history.
    scripted = [
        (ord("3"), int(SpecialToken.FLAG_CONTINUE)),
        (ord("1"), int(SpecialToken.FLAG_CONTINUE)),
        (ord("1"), int(SpecialToken.FLAG_FINISHED)),
    ]
    model = _ScriptedModel(scripted)

    steps = greedy_generate_cls(model, alphabet, x)  # ty: ignore[invalid-argument-type]
    assert model.training is False
    assert steps == scripted
    assert model.seen_examples == [
        build_example(alphabet, x, ()),
        build_example(alphabet, x, (ord("3"),)),
        build_example(alphabet, x, (ord("3"), ord("1"))),
    ]


def test_greedy_generate_cls_stops_early_on_premature_flag_finished():
    alphabet = b"0123"
    x = b"130"
    scripted = [
        (ord("2"), int(SpecialToken.FLAG_FINISHED)),
        (ord("0"), int(SpecialToken.FLAG_CONTINUE)),
    ]
    model = _ScriptedModel(scripted)

    steps = greedy_generate_cls(model, alphabet, x)  # ty: ignore[invalid-argument-type]
    assert steps == [scripted[0]]
    assert len(model.seen_examples) == 1


def test_greedy_generate_cls_stops_at_len_x_when_flag_finished_never_emitted():
    alphabet = b"0123"
    x = b"13"
    scripted = [
        (ord("2"), int(SpecialToken.FLAG_CONTINUE)),
        (ord("0"), int(SpecialToken.FLAG_CONTINUE)),
    ]
    model = _ScriptedModel(scripted)

    steps = greedy_generate_cls(model, alphabet, x)  # ty: ignore[invalid-argument-type]
    assert len(steps) == 2
    assert steps == scripted


def test_evaluate_cls_computes_exact_match_step_and_halt_accuracy():
    dataset = SuccessorClsDataset(alphabet_size=4, x_length=3, seed=7)
    # 3 problems of length L = 3:
    # - Problem 0: all 3 steps completely right -> EM=True, steps=3/3, halt=True
    # - Problem 1: wrong o_0 (CONTINUE), right o_1 (CONTINUE), right o_2 (wrong CONTINUE) -> EM=False, steps=2/3, halt=False
    # - Problem 2: premature FLAG_FINISHED on step 0 (`(o_0, FLAG_FINISHED)`) -> rollout stops at k=0,
    #   so unreached steps 1..2 score 0 (`E-3`, `E-8`) -> EM=False, steps=1/3, halt=False
    items = list(itertools.islice(dataset, 3))
    table: dict[tuple[tuple[int, ...], tuple[int, ...]], list[tuple[int, int]]] = {}
    for idx, item in enumerate(items):
        alphabet, x, _ = _parse_example_input_ids(item.example.input_ids)
        steps = [
            (s[0], s[1])
            for s in item.labels
            if isinstance(s, tuple) and s[0] != IGNORE_INDEX
        ]
        if idx == 0:
            table[(alphabet, x)] = steps
        elif idx == 1:
            table[(alphabet, x)] = [
                ((steps[0][0] + 1) % VOCAB_SIZE, steps[0][1]),
                steps[1],
                (steps[2][0], int(SpecialToken.FLAG_CONTINUE)),
            ]
        else:
            table[(alphabet, x)] = [
                (steps[0][0], int(SpecialToken.FLAG_FINISHED)),
                steps[1],
                steps[2],
            ]

    class _TableClsModel:
        training = True
        device = torch.device("cpu")

        def eval(self):
            self.training = False
            return self

        def __call__(
            self, input_ids, lengths=None, token_type_ids=None, position_ids=None
        ):
            assert lengths is not None
            b_sz = input_ids.size(0)
            logits_o = torch.zeros(b_sz, VOCAB_SIZE)
            logits_f = torch.zeros(b_sz, VOCAB_SIZE)
            for b in range(b_sz):
                seq = input_ids[b, : int(lengths[b].item())].tolist()
                alphabet, x, output = _parse_example_input_ids(seq)
                o_k, flag_k = table[(alphabet, x)][len(output)]
                logits_o[b, o_k] = 10.0
                logits_f[b, flag_k] = 10.0
            return logits_o, logits_f

    model = _TableClsModel()
    m_b1 = evaluate_cls(
        model,  # ty: ignore[invalid-argument-type]
        items,
        num_problems=3,
        batch_size=1,
    )
    m_b2 = evaluate_cls(
        model,  # ty: ignore[invalid-argument-type]
        items,
        num_problems=3,
        batch_size=2,
    )
    assert model.training is False
    assert m_b1 == m_b2
    assert m_b2.exact_match == pytest.approx(1 / 3)
    assert m_b2.step_accuracy == pytest.approx(6 / 9)
    assert m_b2.halt_accuracy == pytest.approx(1 / 3)


def test_teacher_forced_and_free_running_exact_match_agree_and_batch_size_invariance():
    num_problems = 20
    alphabet_size = 4
    x_length = 3
    seed = 123

    dataset = SuccessorClsDataset(
        alphabet_size=alphabet_size, x_length=x_length, seed=seed
    )
    model = _WrapBlindModel()

    metrics_b1 = evaluate_cls(
        model,  # ty: ignore[invalid-argument-type]
        dataset,
        num_problems=num_problems,
        batch_size=1,
    )
    metrics_b7 = evaluate_cls(
        model,  # ty: ignore[invalid-argument-type]
        dataset,
        num_problems=num_problems,
        batch_size=7,
    )
    assert metrics_b1 == metrics_b7
    assert 0.0 < metrics_b1.exact_match < 1.0
    assert metrics_b1.wrap_around_accuracy == 0.0

    # When no input symbol equals `alphabet[-1]`, `wrap_around_accuracy` is `None`.
    no_wrap_ex = build_example(b"0123", b"012", b"12")
    no_wrap_labels = ((IGNORE_INDEX, IGNORE_INDEX),) * (len(no_wrap_ex) - 3) + (
        (ord("1"), int(SpecialToken.FLAG_CONTINUE)),
        (ord("2"), int(SpecialToken.FLAG_CONTINUE)),
        (ord("3"), int(SpecialToken.FLAG_FINISHED)),
    )
    m_no_wrap = evaluate_cls(
        model,  # ty: ignore[invalid-argument-type]
        [LabelledExample(example=no_wrap_ex, labels=no_wrap_labels)],
        num_problems=1,
    )
    assert m_no_wrap.exact_match == 1.0
    assert m_no_wrap.wrap_around_accuracy is None

    # Run free-running `greedy_generate_cls` on the exact same `num_problems` problems
    all_items = list(itertools.islice(dataset, num_problems))
    free_running_em_count = 0
    for item in all_items:
        alphabet, x, _ = _parse_example_input_ids(item.example.input_ids)
        expected_steps = [
            s for s in item.labels if isinstance(s, tuple) and s[0] != IGNORE_INDEX
        ]
        steps = greedy_generate_cls(
            model,  # ty: ignore[invalid-argument-type]
            alphabet,
            x,
        )
        if steps == expected_steps:
            free_running_em_count += 1

    assert free_running_em_count / num_problems == pytest.approx(metrics_b1.exact_match)


@pytest.mark.parametrize("embedding_mode", list(EmbeddingMode))
def test_evaluate_cls_runs_real_transformer_end_to_end(embedding_mode: EmbeddingMode):
    seed_everything(0)
    use_tt = embedding_mode in (
        EmbeddingMode.TOKEN_TYPE_PE,
        EmbeddingMode.TOKEN_TYPE_NOPE,
    )
    d_pos = 8 if embedding_mode == EmbeddingMode.TOKEN_TYPE_PE else 0
    d_scratch = (0 if use_tt else 16) + (8 - d_pos)
    model = Transformer(
        head_type=HeadType.PARALLEL_CLASSIFICATION,
        num_classes=(VOCAB_SIZE, VOCAB_SIZE),
        n_layers=1,
        n_heads=4,
        d_ff=32,
        use_token_type=use_tt,
        d_position=d_pos,
        d_scratch=d_scratch,
    )
    dataset = SuccessorClsDataset(
        alphabet_size=4, x_length=3, embedding_mode=embedding_mode, seed=99
    )
    items = list(itertools.islice(dataset, 4))
    m_b1 = evaluate_cls(model, items, num_problems=4, batch_size=1)
    m_b3 = evaluate_cls(model, items, num_problems=4, batch_size=3)
    assert m_b1 == m_b3
    assert 0.0 <= m_b3.exact_match <= 1.0
    assert 0.0 <= m_b3.step_accuracy <= 1.0
    assert 0.0 <= m_b3.halt_accuracy <= 1.0

    # Verify KV-cached `evaluate_cls` rollout matches uncached `greedy_generate_cls`.
    from experiments.successor.variants.cls.evaluation import (
        _rollout_cls_chunk,
        _slice_prefix_example,
    )

    prefixes = [_slice_prefix_example(it.example, len(it.example) - 2) for it in items]
    cached = _rollout_cls_chunk(model, prefixes, [3] * len(items), device=model.device)
    for it, cached_steps in zip(items, cached, strict=True):
        alphabet, x, _ = _parse_example_input_ids(it.example.input_ids)
        uncached_steps = greedy_generate_cls(
            model, alphabet, x, embedding_mode=embedding_mode
        )
        assert cached_steps == uncached_steps


def test_evaluate_cls_validation_errors():
    seed_everything(0)
    model = Transformer(
        head_type=HeadType.PARALLEL_CLASSIFICATION,
        num_classes=(VOCAB_SIZE, VOCAB_SIZE),
        n_layers=1,
        n_heads=4,
        d_ff=32,
        d_position=8,
        d_scratch=0,
    )
    dataset = SuccessorClsDataset(alphabet_size=4, x_length=2, seed=0)

    with pytest.raises(ValueError, match="num_problems must be >= 1"):
        evaluate_cls(model, dataset, num_problems=0)
    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        evaluate_cls(model, dataset, num_problems=1, batch_size=0)
    with pytest.raises(ValueError, match="dataset exhausted early"):
        evaluate_cls(model, [], num_problems=1)

    ex = build_example(b"01", b"0")
    # Label length mismatch
    with pytest.raises(ValueError, match="expected per-position labels"):
        evaluate_cls(
            model,
            [
                LabelledExample(
                    example=ex, labels=((ord("1"), int(SpecialToken.FLAG_FINISHED)),)
                )
            ],
            num_problems=1,
        )

    # 1D labels instead of 2-tuple per position
    with pytest.raises(ValueError, match="expected per-position 2-tuple labels"):
        evaluate_cls(
            model,
            [LabelledExample(example=ex, labels=(IGNORE_INDEX,) * len(ex))],
            num_problems=1,
        )

    # All positions ignored
    with pytest.raises(ValueError, match="at least 1 non-ignored step"):
        evaluate_cls(
            model,
            [
                LabelledExample(
                    example=ex, labels=((IGNORE_INDEX, IGNORE_INDEX),) * len(ex)
                )
            ],
            num_problems=1,
        )

    # Final step flag not FLAG_FINISHED
    bad_final_labels = ((IGNORE_INDEX, IGNORE_INDEX),) * (len(ex) - 1) + (
        (ord("1"), int(SpecialToken.FLAG_CONTINUE)),
    )
    with pytest.raises(
        ValueError, match="expected final cls step flag to be FLAG_FINISHED"
    ):
        evaluate_cls(
            model,
            [LabelledExample(example=ex, labels=bad_final_labels)],
            num_problems=1,
        )

    # Mismatched IGNORE_INDEX within a 2-tuple step label
    for unpaired in (
        (ord("1"), IGNORE_INDEX),
        (IGNORE_INDEX, int(SpecialToken.FLAG_FINISHED)),
    ):
        bad_pair_labels = ((IGNORE_INDEX, IGNORE_INDEX),) * (len(ex) - 1) + (unpaired,)
        with pytest.raises(
            ValueError, match="must both be IGNORE_INDEX or both supervised"
        ):
            evaluate_cls(
                model,
                [LabelledExample(example=ex, labels=bad_pair_labels)],
                num_problems=1,
            )

    # Non-contiguous cls label mask (supervised before ignored, or trailing ignore)
    ex_two = build_example(b"0123", b"13", b"2")
    with pytest.raises(ValueError, match="contiguous suffix"):
        evaluate_cls(
            model,
            [
                LabelledExample(
                    example=ex_two,
                    labels=((ord("2"), int(SpecialToken.FLAG_CONTINUE)),)
                    + ((IGNORE_INDEX, IGNORE_INDEX),) * (len(ex_two) - 2)
                    + ((ord("0"), int(SpecialToken.FLAG_FINISHED)),),
                )
            ],
            num_problems=1,
        )
    with pytest.raises(ValueError, match="contiguous suffix"):
        evaluate_cls(
            model,
            [
                LabelledExample(
                    example=ex_two,
                    labels=((IGNORE_INDEX, IGNORE_INDEX),) * (len(ex_two) - 2)
                    + (
                        (ord("0"), int(SpecialToken.FLAG_FINISHED)),
                        (IGNORE_INDEX, IGNORE_INDEX),
                    ),
                )
            ],
            num_problems=1,
        )

    # n_steps != len(x) (both fewer and more target steps than len(x))
    ex_short_out = build_example(b"0123", b"130", b"")
    with pytest.raises(ValueError, match="expected 3 cls target steps matching len"):
        evaluate_cls(
            model,
            [
                LabelledExample(
                    example=ex_short_out,
                    labels=((IGNORE_INDEX, IGNORE_INDEX),) * (len(ex_short_out) - 1)
                    + ((ord("2"), int(SpecialToken.FLAG_FINISHED)),),
                )
            ],
            num_problems=1,
        )
    ex_long_out = build_example(b"0123", b"1", b"20")
    with pytest.raises(ValueError, match="expected 1 cls target steps matching len"):
        evaluate_cls(
            model,
            [
                LabelledExample(
                    example=ex_long_out,
                    labels=((IGNORE_INDEX, IGNORE_INDEX),) * (len(ex_long_out) - 3)
                    + (
                        (ord("2"), int(SpecialToken.FLAG_CONTINUE)),
                        (ord("0"), int(SpecialToken.FLAG_CONTINUE)),
                        (ord("1"), int(SpecialToken.FLAG_FINISHED)),
                    ),
                )
            ],
            num_problems=1,
        )

    # Hand-constructed Example with out-of-alphabet x[1] raises ValueError (not KeyError)
    bad_x_cls = Example(
        input_ids=(
            int(SpecialToken.BOS),
            ord("0"),
            ord("1"),
            int(SpecialToken.SEP),
            ord("0"),
            ord("9"),
            int(SpecialToken.SEP),
            ord("1"),
        ),
        token_type_ids=(0, 1, 1, 0, 2, 2, 0, 3),
        position_ids=(0, 0, 1, 0, 0, 1, 0, 1),
    )
    with pytest.raises(ValueError, match="position 1 not found in prompt alphabet"):
        evaluate_cls(
            model,
            [
                LabelledExample(
                    example=bad_x_cls,
                    labels=((IGNORE_INDEX, IGNORE_INDEX),) * 6
                    + (
                        (ord("1"), int(SpecialToken.FLAG_CONTINUE)),
                        (ord("0"), int(SpecialToken.FLAG_FINISHED)),
                    ),
                )
            ],
            num_problems=1,
        )

    lm_model = Transformer(
        head_type=HeadType.SUBSPACE_LM,
        n_layers=1,
        n_heads=4,
        d_ff=32,
        d_position=8,
        d_scratch=0,
    )
    with pytest.raises(ValueError, match="2-head ParallelClassificationHead"):
        evaluate_cls(lm_model, dataset, num_problems=1)
    with pytest.raises(ValueError, match="2-head ParallelClassificationHead"):
        greedy_generate_cls(lm_model, b"01", b"0")


class _ScriptedArModel:
    """Fake per-position model returning scripted next-token argmax predictions."""

    def __init__(self, scripted_tokens: Sequence[Token]) -> None:
        self._tokens = list(scripted_tokens)
        self._cursor = 0
        self.training = True
        self.device = torch.device("cpu")
        self.seen_examples: list[Example] = []

    def eval(self) -> "_ScriptedArModel":
        self.training = False
        return self

    def __call__(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        logits = torch.zeros(batch_size, seq_len, VOCAB_SIZE)
        for b in range(batch_size):
            n = int(lengths[b].item()) if lengths is not None else seq_len
            self.seen_examples.append(
                Example(
                    input_ids=tuple(input_ids[b, :n].tolist()),
                    token_type_ids=(
                        tuple(token_type_ids[b, :n].tolist())
                        if token_type_ids is not None
                        else None
                    ),
                    position_ids=(
                        tuple(position_ids[b, :n].tolist())
                        if position_ids is not None
                        else None
                    ),
                )
            )
            tok = self._tokens[self._cursor]
            self._cursor += 1
            logits[b, n - 1, tok] = 10.0
        return logits


def test_greedy_generate_ar_stops_on_eos_and_caps_at_len_x_plus_one():
    alphabet = b"0123"
    x = b"13"

    # Script 2 successor symbols ('2', '0') followed by EOS
    scripted = [ord("2"), ord("0"), int(SpecialToken.EOS)]
    model = _ScriptedArModel(scripted)
    output = greedy_generate_ar(
        model,  # ty: ignore[invalid-argument-type]
        alphabet,
        x,
    )
    assert model.training is False
    assert output == scripted
    assert model.seen_examples == [
        build_example(alphabet, x, (), embedding_mode=EmbeddingMode.NOPE),
        build_example(alphabet, x, (ord("2"),), embedding_mode=EmbeddingMode.NOPE),
        build_example(
            alphabet, x, (ord("2"), ord("0")), embedding_mode=EmbeddingMode.NOPE
        ),
    ]

    # Premature EOS at step 0 stops generation immediately
    early_model = _ScriptedArModel([int(SpecialToken.EOS), ord("2")])
    early_output = greedy_generate_ar(
        early_model,  # ty: ignore[invalid-argument-type]
        alphabet,
        x,
    )
    assert early_output == [int(SpecialToken.EOS)]
    assert len(early_model.seen_examples) == 1

    # When EOS is never emitted, stops after L + 1 tokens
    never_halt_model = _ScriptedArModel([ord("2"), ord("0"), ord("1"), ord("3")])
    never_halt_output = greedy_generate_ar(
        never_halt_model,  # ty: ignore[invalid-argument-type]
        alphabet,
        x,
    )
    assert never_halt_output == [ord("2"), ord("0"), ord("1")]
    assert len(never_halt_model.seen_examples) == 3


def test_greedy_generate_ar_and_cls_support_in_context_offset():
    alphabet = b"01234"
    x = b"13"

    ar_scripted = [ord("3"), ord("0"), int(SpecialToken.EOS)]
    ar_model = _ScriptedArModel(ar_scripted)
    ar_out = greedy_generate_ar(ar_model, alphabet, x, offset=2)  # ty: ignore[invalid-argument-type]
    assert ar_out == ar_scripted
    assert ar_model.seen_examples == [
        build_example(alphabet, x, (), offset=2, embedding_mode=EmbeddingMode.NOPE),
        build_example(
            alphabet, x, (ord("3"),), offset=2, embedding_mode=EmbeddingMode.NOPE
        ),
        build_example(
            alphabet,
            x,
            (ord("3"), ord("0")),
            offset=2,
            embedding_mode=EmbeddingMode.NOPE,
        ),
    ]

    cls_scripted = [
        (ord("3"), int(SpecialToken.FLAG_CONTINUE)),
        (ord("0"), int(SpecialToken.FLAG_FINISHED)),
    ]
    cls_model = _ScriptedModel(cls_scripted)
    cls_out = greedy_generate_cls(cls_model, alphabet, x, offset=2)  # ty: ignore[invalid-argument-type]
    assert cls_out == cls_scripted
    assert cls_model.seen_examples == [
        build_example(alphabet, x, (), offset=2),
        build_example(alphabet, x, (ord("3"),), offset=2),
    ]


def test_parse_prompt_prefix_and_resolve_problem_offset():
    from experiments.successor.evaluation import (
        parse_prompt_prefix,
        resolve_problem_offset,
    )

    ex_plain = build_example(b"0123", b"130")
    assert parse_prompt_prefix(ex_plain.input_ids) == (
        tuple(b"0123"),
        tuple(b"130"),
        None,
    )
    assert resolve_problem_offset(b"0123", b"130", ord("3"), None) == 2

    ex_ctx = build_example(b"01234", b"134", offset=2)
    assert parse_prompt_prefix(ex_ctx.input_ids) == (
        tuple(b"01234"),
        tuple(b"134"),
        2,
    )
    assert resolve_problem_offset(b"01234", b"134", ord("3"), 2) == 2

    with pytest.raises(ValueError, match="disagrees with target offset"):
        resolve_problem_offset(b"01234", b"134", ord("2"), 2)
    with pytest.raises(ValueError, match="single offset symbol"):
        parse_prompt_prefix(
            (
                int(SpecialToken.BOS),
                ord("0"),
                ord("1"),
                int(SpecialToken.SEP),
                ord("0"),
                ord("1"),
                int(SpecialToken.SEP),
                ord("0"),
                int(SpecialToken.SEP),
            )
        )
    with pytest.raises(ValueError, match="not found in prompt alphabet"):
        parse_prompt_prefix(
            (
                int(SpecialToken.BOS),
                ord("0"),
                ord("1"),
                int(SpecialToken.SEP),
                ord("9"),
                int(SpecialToken.SEP),
                ord("0"),
                int(SpecialToken.SEP),
            )
        )
    # Alphabet invariants: len >= 2, no duplicates, all in SYMBOL_RANGE.
    with pytest.raises(ValueError, match="at least 2 symbols"):
        parse_prompt_prefix(
            (
                int(SpecialToken.BOS),
                ord("0"),
                int(SpecialToken.SEP),
                ord("0"),
                int(SpecialToken.SEP),
            )
        )
    with pytest.raises(ValueError, match="must not contain duplicates"):
        parse_prompt_prefix(
            (
                int(SpecialToken.BOS),
                ord("0"),
                ord("0"),
                int(SpecialToken.SEP),
                ord("0"),
                int(SpecialToken.SEP),
            )
        )
    with pytest.raises(ValueError, match="is not a symbol"):
        parse_prompt_prefix(
            (
                int(SpecialToken.BOS),
                ord("0"),
                int(SpecialToken.BOS),
                int(SpecialToken.SEP),
                ord("0"),
                int(SpecialToken.SEP),
            )
        )
    with pytest.raises(ValueError, match="is not a symbol"):
        parse_prompt_prefix(
            (
                int(SpecialToken.BOS),
                ord("0"),
                ord("1"),
                int(SpecialToken.SEP),
                ord("0"),
                int(SpecialToken.EOS),
                int(SpecialToken.SEP),
            )
        )
    # Out-of-alphabet x[k] (including k >= 1) raises ValueError, not KeyError.
    with pytest.raises(ValueError, match="position 1 not found in prompt alphabet"):
        parse_prompt_prefix(
            (
                int(SpecialToken.BOS),
                ord("0"),
                ord("1"),
                int(SpecialToken.SEP),
                ord("0"),
                ord("9"),
                int(SpecialToken.SEP),
            )
        )


def test_evaluate_general_offset_wrap_around_and_diagnostic_slices():
    from experiments.successor.evaluation import EvalMetrics, parse_prompt_prefix
    from experiments.successor.variants.ar.inputs import build_ar_labelled_example
    from experiments.successor.variants.cls.inputs import build_cls_labelled_example

    # 3 problems spanning B in {4, 5} and offset in {0, 2}:
    # - p0: B=5, offset=2, x='134' -> wraps on '3' (rank 3) and '4' (rank 4); script 1 of 2 wraps right
    # - p1: B=5, offset=0, x='134' -> 0 wrap steps (wrap_around_accuracy is None for offset 0)
    # - p2: B=4, offset=2, x='023' -> wraps on '2' and '3'; script all steps right
    p0_args = (b"01234", b"134", 2)
    p1_args = (b"01234", b"134", 0)
    p2_args = (b"0123", b"023", 2)

    ar_items = [
        build_ar_labelled_example(a, x, offset=n, include_offset=True)
        for a, x, n in (p0_args, p1_args, p2_args)
    ]
    cls_items = [
        build_cls_labelled_example(a, x, offset=n, include_offset=True)
        for a, x, n in (p0_args, p1_args, p2_args)
    ]

    # Scripted predictions keyed by (alphabet, x, offset):
    # p0 gets k=0 ('3') right, k=1 ('0', wrap) wrong -> '4', k=2 ('1', wrap) right -> 1/2 wraps
    ar_preds: dict[tuple[tuple[int, ...], tuple[int, ...], int], list[int]] = {
        (tuple(b"01234"), tuple(b"134"), 2): [
            ord("3"),
            ord("4"),
            ord("1"),
            int(SpecialToken.EOS),
        ],
        (tuple(b"01234"), tuple(b"134"), 0): [
            ord("1"),
            ord("3"),
            ord("4"),
            int(SpecialToken.EOS),
        ],
        (tuple(b"0123"), tuple(b"023"), 2): [
            ord("2"),
            ord("0"),
            ord("1"),
            int(SpecialToken.EOS),
        ],
    }

    def _split_seq(
        seq: Sequence[int],
    ) -> tuple[tuple[int, ...], tuple[int, ...], int, int]:
        seps = [i for i, tok in enumerate(seq) if tok == SpecialToken.SEP]
        alphabet, x, off = parse_prompt_prefix(seq[: seps[2] + 1])
        assert off is not None
        return alphabet, x, off, len(seq) - (seps[2] + 1)

    class _OffsetArModel:
        device = torch.device("cpu")

        def eval(self):
            return self

        def __call__(
            self, input_ids, lengths=None, token_type_ids=None, position_ids=None
        ):
            assert lengths is not None
            b_sz, seq_len = input_ids.shape
            logits = torch.zeros(b_sz, seq_len, VOCAB_SIZE)
            for b in range(b_sz):
                n_len = int(lengths[b].item())
                alphabet, x, off, step = _split_seq(input_ids[b, :n_len].tolist())
                logits[b, n_len - 1, ar_preds[(alphabet, x, off)][step]] = 10.0
            return logits

    class _OffsetClsModel:
        device = torch.device("cpu")

        def eval(self):
            return self

        def __call__(
            self, input_ids, lengths=None, token_type_ids=None, position_ids=None
        ):
            assert lengths is not None
            b_sz = input_ids.size(0)
            logits_o = torch.zeros(b_sz, VOCAB_SIZE)
            logits_f = torch.zeros(b_sz, VOCAB_SIZE)
            for b in range(b_sz):
                n_len = int(lengths[b].item())
                alphabet, x, off, step = _split_seq(input_ids[b, :n_len].tolist())
                tok = ar_preds[(alphabet, x, off)][step]
                flag = (
                    int(SpecialToken.FLAG_FINISHED)
                    if step == len(x) - 1
                    else int(SpecialToken.FLAG_CONTINUE)
                )
                logits_o[b, tok] = 10.0
                logits_f[b, flag] = 10.0
            return logits_o, logits_f

    for eval_fn, model, items in (
        (evaluate_ar, _OffsetArModel(), ar_items),
        (evaluate_cls, _OffsetClsModel(), cls_items),
    ):
        by_size: dict[int, EvalMetrics] = {}
        by_offset: dict[int, EvalMetrics] = {}
        m = eval_fn(
            model,  # ty: ignore[invalid-argument-type]
            items,
            num_problems=3,
            batch_size=2,
            per_alphabet_size_metrics=by_size,
            per_offset_metrics=by_offset,
        )
        assert m.exact_match == pytest.approx(2 / 3)
        assert m.step_accuracy == pytest.approx(8 / 9)
        assert m.halt_accuracy == pytest.approx(1.0)
        assert m.wrap_around_accuracy == pytest.approx(3 / 4)

        assert set(by_size.keys()) == {4, 5}
        assert by_size[4].exact_match == pytest.approx(1.0)
        assert by_size[4].wrap_around_accuracy == pytest.approx(1.0)
        assert by_size[5].exact_match == pytest.approx(0.5)
        assert by_size[5].wrap_around_accuracy == pytest.approx(0.5)

        assert set(by_offset.keys()) == {0, 2}
        assert by_offset[0].exact_match == pytest.approx(1.0)
        assert by_offset[0].wrap_around_accuracy is None
        assert by_offset[2].exact_match == pytest.approx(0.5)
        assert by_offset[2].wrap_around_accuracy == pytest.approx(3 / 4)

    # Also verify real Transformer KV-cached rollout with mixed B + include_offset=True
    # matches uncached greedy_generate_* and is batch-size invariant.
    seed_everything(0)
    ar_tf = Transformer(
        head_type=HeadType.SUBSPACE_LM,
        n_layers=1,
        n_heads=4,
        d_ff=32,
        use_token_type=False,
        d_position=0,
        d_scratch=24,
    )
    mixed_ar = list(
        itertools.islice(
            SuccessorArDataset(
                alphabet_sizes=(3, 6),
                offsets="nonzero",
                include_offset=True,
                x_length=3,
                seed=19,
            ),
            4,
        )
    )
    assert evaluate_ar(ar_tf, mixed_ar, num_problems=4, batch_size=1) == evaluate_ar(
        ar_tf, mixed_ar, num_problems=4, batch_size=4
    )

    cls_tf = Transformer(
        head_type=HeadType.PARALLEL_CLASSIFICATION,
        num_classes=(VOCAB_SIZE, VOCAB_SIZE),
        n_layers=1,
        n_heads=4,
        d_ff=32,
        use_token_type=True,
        d_position=8,
        d_scratch=0,
    )
    mixed_cls = list(
        itertools.islice(
            SuccessorClsDataset(
                alphabet_sizes=(3, 6),
                offsets="nonzero",
                include_offset=True,
                x_length=3,
                seed=19,
            ),
            4,
        )
    )
    assert evaluate_cls(
        cls_tf, mixed_cls, num_problems=4, batch_size=1
    ) == evaluate_cls(cls_tf, mixed_cls, num_problems=4, batch_size=4)


def test_evaluate_output_corruption_probe_ar_and_cls():
    from experiments.successor.inputs import (
        OutputCorruptionType,
        SuccessorProblem,
        TokenType,
        iter_problems,
    )
    from experiments.successor.variants.ar.evaluation import (
        evaluate_output_corruption_ar,
    )
    from experiments.successor.variants.cls.evaluation import (
        evaluate_output_corruption_cls,
    )
    from yessir.alphabet import SymbolSet

    # Two fixed problems of L=4, B=4, offset=1:
    # - p0: x='1302' -> o='2013'; step k=2 has x[2]='0' (non-wrap), o_2='1'
    # - p1: x='0132' -> o='1203'; step k=2 has x[2]='3' (wrap), o_2='0'
    problems = [
        SuccessorProblem(alphabet=tuple(b"0123"), x=tuple(b"1302"), offset=1),
        SuccessorProblem(alphabet=tuple(b"0123"), x=tuple(b"0132"), offset=1),
    ]

    # Fake models that inspect the forced prefix at query index P - 1 + k and record seen Examples.
    # They fail ONLY if the immediately preceding query token (o_{k-1}) was corrupted to [SEP].
    class _ProbeArModel:
        device = torch.device("cpu")

        def __init__(self) -> None:
            self.seen: list[Example] = []

        def eval(self):
            return self

        def __call__(
            self, input_ids, lengths=None, token_type_ids=None, position_ids=None
        ):
            assert lengths is not None
            b_sz, seq_len = input_ids.shape
            logits = torch.zeros(b_sz, seq_len, VOCAB_SIZE)
            for b in range(b_sz):
                n = int(lengths[b].item())
                ids = tuple(input_ids[b, :n].tolist())
                self.seen.append(Example(input_ids=ids))
                alphabet = ids[1:5]
                x = ids[6:10]
                k = n - 11
                o_k, _ = reference_step(alphabet, x, k)
                pred = alphabet[0] if ids[-1] == SpecialToken.SEP else o_k
                logits[b, n - 1, pred] = 10.0
            return logits

    class _ProbeClsModel:
        device = torch.device("cpu")

        def __init__(self) -> None:
            self.seen: list[Example] = []

        def eval(self):
            return self

        def __call__(
            self, input_ids, lengths=None, token_type_ids=None, position_ids=None
        ):
            assert lengths is not None
            b_sz = input_ids.size(0)
            logits_o = torch.zeros(b_sz, VOCAB_SIZE)
            logits_f = torch.zeros(b_sz, VOCAB_SIZE)
            for b in range(b_sz):
                n = int(lengths[b].item())
                ids = tuple(input_ids[b, :n].tolist())
                tt = (
                    tuple(token_type_ids[b, :n].tolist())
                    if token_type_ids is not None
                    else None
                )
                pos = (
                    tuple(position_ids[b, :n].tolist())
                    if position_ids is not None
                    else None
                )
                self.seen.append(
                    Example(input_ids=ids, token_type_ids=tt, position_ids=pos)
                )
                alphabet = ids[1:5]
                x = ids[6:10]
                k = n - 11
                o_k, flag_k = reference_step(alphabet, x, k)
                pred_o = alphabet[0] if ids[-1] == SpecialToken.SEP else o_k
                logits_o[b, pred_o] = 10.0
                logits_f[b, int(flag_k)] = 10.0
            return logits_o, logits_f

    # Corrupting position 0 (< k - 1) to [SEP] leaves query token o_1 clean -> 100% accuracy,
    # and TokenType.OUTPUT / position_ids stay preserved on the mutated [SEP].
    ar_probe_early = _ProbeArModel()
    m_ar_early = evaluate_output_corruption_ar(
        ar_probe_early,  # ty: ignore[invalid-argument-type]
        problems,
        step_k=2,
        corrupt_positions=(0,),
        corruption_type=OutputCorruptionType.SEP,
        include_offset=False,
        num_problems=2,
    )
    assert m_ar_early.step_accuracy == 1.0
    assert m_ar_early.wrap_around_accuracy == 1.0
    assert m_ar_early.flag_accuracy is None
    assert ar_probe_early.seen[0].input_ids[11:] == (int(SpecialToken.SEP), ord("0"))

    cls_probe_early = _ProbeClsModel()
    m_cls_early = evaluate_output_corruption_cls(
        cls_probe_early,  # ty: ignore[invalid-argument-type]
        problems,
        step_k=2,
        corrupt_positions=(0,),
        corruption_type=OutputCorruptionType.SEP,
        include_offset=False,
        num_problems=2,
    )
    assert m_cls_early.step_accuracy == 1.0
    assert m_cls_early.wrap_around_accuracy == 1.0
    assert m_cls_early.flag_accuracy == 1.0
    assert cls_probe_early.seen[0].input_ids[11:] == (int(SpecialToken.SEP), ord("0"))
    assert cls_probe_early.seen[0].token_type_ids is not None
    assert cls_probe_early.seen[0].token_type_ids[11:] == (
        TokenType.OUTPUT,
        TokenType.OUTPUT,
    )
    assert cls_probe_early.seen[0].position_ids is not None
    assert cls_probe_early.seen[0].position_ids[11:] == (1, 2)

    # Corrupting position k - 1 = 1 to [SEP] causes p0 (o_2='1' != '0') to fail while p1 (o_2='0') matches -> 0.5.
    m_ar_last = evaluate_output_corruption_ar(
        _ProbeArModel(),  # ty: ignore[invalid-argument-type]
        problems,
        step_k=2,
        corrupt_positions=(1,),
        corruption_type=OutputCorruptionType.SEP,
        include_offset=False,
        num_problems=2,
    )
    assert m_ar_last.step_accuracy == pytest.approx(0.5)
    assert m_ar_last.wrap_around_accuracy == 1.0

    # Real Transformers: batch-size invariance across mixed B + include_offset=True.
    seed_everything(0)
    stream = list(
        itertools.islice(
            iter_problems(
                alphabet_sizes=(4, 6),
                offsets="nonzero",
                x_length=4,
                symbol_pool=tuple(SymbolSet.ALL),
                seed=55,
            ),
            6,
        )
    )
    ar_tf = Transformer(
        head_type=HeadType.SUBSPACE_LM,
        n_layers=1,
        n_heads=4,
        d_ff=32,
        use_token_type=False,
        d_position=0,
        d_scratch=24,
    )
    cls_tf = Transformer(
        head_type=HeadType.PARALLEL_CLASSIFICATION,
        num_classes=(VOCAB_SIZE, VOCAB_SIZE),
        n_layers=1,
        n_heads=4,
        d_ff=32,
        use_token_type=True,
        d_position=8,
        d_scratch=0,
    )
    for kind in OutputCorruptionType:
        assert evaluate_output_corruption_ar(
            ar_tf,
            stream,
            step_k=3,
            corrupt_positions=(0, 2),
            corruption_type=kind,
            include_offset=True,
            num_problems=6,
            batch_size=1,
            seed=99,
        ) == evaluate_output_corruption_ar(
            ar_tf,
            stream,
            step_k=3,
            corrupt_positions=(0, 2),
            corruption_type=kind,
            include_offset=True,
            num_problems=6,
            batch_size=4,
            seed=99,
        )
        assert evaluate_output_corruption_cls(
            cls_tf,
            stream,
            step_k=3,
            corrupt_positions=(0, 2),
            corruption_type=kind,
            include_offset=True,
            num_problems=6,
            batch_size=1,
            seed=99,
        ) == evaluate_output_corruption_cls(
            cls_tf,
            stream,
            step_k=3,
            corrupt_positions=(0, 2),
            corruption_type=kind,
            include_offset=True,
            num_problems=6,
            batch_size=4,
            seed=99,
        )

    # Validation errors on probe APIs (including required include_offset and num_corrupt_positions).
    with pytest.raises(TypeError, match="include_offset"):
        evaluate_output_corruption_ar(  # ty: ignore[missing-argument]
            ar_tf, stream, step_k=1, corrupt_positions=(0,), num_problems=1
        )
    with pytest.raises(TypeError, match="include_offset"):
        evaluate_output_corruption_cls(  # ty: ignore[missing-argument]
            cls_tf, stream, step_k=1, corrupt_positions=(0,), num_problems=1
        )
    with pytest.raises(ValueError, match="step_k must be an int >= 1"):
        evaluate_output_corruption_ar(
            ar_tf,
            stream,
            step_k=0,
            corrupt_positions=(),
            include_offset=True,
            num_problems=1,
        )
    with pytest.raises(ValueError, match="step_k \\(4\\) must be < len\\(x\\) \\(4\\)"):
        evaluate_output_corruption_cls(
            cls_tf,
            stream,
            step_k=4,
            corrupt_positions=(0,),
            include_offset=True,
            num_problems=1,
        )
    with pytest.raises(ValueError, match="out of range"):
        evaluate_output_corruption_ar(
            ar_tf,
            stream,
            step_k=2,
            corrupt_positions=(2,),
            include_offset=True,
            num_problems=1,
        )
    with pytest.raises(
        ValueError,
        match="specify exactly one of corrupt_positions or num_corrupt_positions",
    ):
        evaluate_output_corruption_ar(
            ar_tf, stream, step_k=2, include_offset=True, num_problems=1
        )
    with pytest.raises(
        ValueError,
        match="specify exactly one of corrupt_positions or num_corrupt_positions",
    ):
        evaluate_output_corruption_cls(
            cls_tf,
            stream,
            step_k=2,
            corrupt_positions=(0,),
            num_corrupt_positions=1,
            include_offset=True,
            num_problems=1,
        )
    for bad_m in (0, 3, True):
        with pytest.raises(
            ValueError, match="num_corrupt_positions must be an int in 1..2"
        ):
            evaluate_output_corruption_ar(
                ar_tf,
                stream,
                step_k=2,
                num_corrupt_positions=bad_m,
                include_offset=True,
                num_problems=1,
            )
    cls_nope_tf = Transformer(
        head_type=HeadType.PARALLEL_CLASSIFICATION,
        num_classes=(VOCAB_SIZE, VOCAB_SIZE),
        n_layers=1,
        n_heads=4,
        d_ff=32,
        use_token_type=False,
        d_position=0,
        d_scratch=24,
    )
    with pytest.raises(ValueError, match="SubspaceLMHead"):
        evaluate_output_corruption_ar(
            cls_nope_tf,
            stream,
            step_k=1,
            corrupt_positions=(0,),
            include_offset=True,
            num_problems=1,
        )
    with pytest.raises(ValueError, match="2-head ParallelClassificationHead"):
        evaluate_output_corruption_cls(
            ar_tf,
            stream,
            step_k=1,
            corrupt_positions=(0,),
            include_offset=True,
            embedding_mode=EmbeddingMode.NOPE,
            num_problems=1,
        )


def test_evaluate_output_corruption_prng_decoupling_count_and_symbol_pool():
    from experiments.successor.evaluation import parse_prompt_prefix
    from experiments.successor.inputs import (
        OutputCorruptionType,
        iter_problems,
    )
    from experiments.successor.variants.ar.evaluation import (
        evaluate_output_corruption_ar,
    )
    from experiments.successor.variants.cls.evaluation import (
        evaluate_output_corruption_cls,
    )
    from yessir.alphabet import SymbolSet

    class _RecorderArModel:
        device = torch.device("cpu")

        def __init__(self) -> None:
            self.seen: list[tuple[int, ...]] = []

        def eval(self):
            return self

        def __call__(
            self, input_ids, lengths=None, token_type_ids=None, position_ids=None
        ):
            assert lengths is not None
            b_sz, seq_len = input_ids.shape
            logits = torch.zeros(b_sz, seq_len, VOCAB_SIZE)
            for b in range(b_sz):
                n = int(lengths[b].item())
                self.seen.append(tuple(input_ids[b, :n].tolist()))
            return logits

    class _RecorderClsModel:
        device = torch.device("cpu")

        def __init__(self) -> None:
            self.seen: list[tuple[int, ...]] = []

        def eval(self):
            return self

        def __call__(
            self, input_ids, lengths=None, token_type_ids=None, position_ids=None
        ):
            assert lengths is not None
            b_sz = input_ids.size(0)
            for b in range(b_sz):
                n = int(lengths[b].item())
                self.seen.append(tuple(input_ids[b, :n].tolist()))
            return (
                torch.zeros(b_sz, VOCAB_SIZE),
                torch.zeros(b_sz, VOCAB_SIZE),
            )

    # 1. PRNG decoupling on Problem 0: under resample_alphabet=False, B=4, offsets=(1,),
    # corrupt_positions=(0,), WRONG_IN_ALPHABET, passing the SAME seed to iter_problems
    # and evaluate_output_corruption_* must allow candidates[2] to be chosen on Problem 0
    # (impossible when both instantiate unseparated random.Random(seed)).
    for eval_fn, model_cls in (
        (evaluate_output_corruption_ar, _RecorderArModel),
        (evaluate_output_corruption_cls, _RecorderClsModel),
    ):
        picked_candidate_2 = False
        for s in range(40):
            prob = next(
                iter_problems(
                    alphabet_size=4,
                    offsets=(1,),
                    x_length=3,
                    symbol_pool=tuple(SymbolSet.DECIMAL[:4]),
                    seed=s,
                    resample_alphabet=False,
                )
            )
            recorder = model_cls()
            eval_fn(
                recorder,  # ty: ignore[invalid-argument-type]
                [prob],
                step_k=2,
                corrupt_positions=(0,),
                corruption_type=OutputCorruptionType.WRONG_IN_ALPHABET,
                include_offset=False,
                symbol_pool=SymbolSet.DECIMAL,
                num_problems=1,
                seed=s,
            )
            o_0 = reference_step(prob.alphabet, prob.x, 0, offset=1)[0]
            candidates = [sym for sym in prob.alphabet if sym != o_0]
            # Prefix length is 1 + 4 + 1 + 3 + 1 = 10; position 10 is corrupted o_0.
            corrupted_o0 = recorder.seen[0][10]
            if corrupted_o0 == candidates[2]:
                picked_candidate_2 = True
                break
        assert picked_candidate_2

    # 2. num_corrupt_positions sweeps corruption count m independently of recency,
    # and include_offset=True preserves [OFFSET] [SEP] in every probe input.
    decimal_pool = tuple(SymbolSet.DECIMAL)
    probs = list(
        itertools.islice(
            iter_problems(
                alphabet_size=4,
                offsets="nonzero",
                x_length=5,
                symbol_pool=decimal_pool,
                seed=123,
            ),
            12,
        )
    )
    for eval_fn, model_cls in (
        (evaluate_output_corruption_ar, _RecorderArModel),
        (evaluate_output_corruption_cls, _RecorderClsModel),
    ):
        rec = model_cls()
        eval_fn(
            rec,  # ty: ignore[invalid-argument-type]
            probs,
            step_k=4,
            num_corrupt_positions=2,
            corruption_type=OutputCorruptionType.OUT_OF_ALPHABET,
            include_offset=True,
            symbol_pool=decimal_pool,
            num_problems=12,
            seed="123:eval:corrupt:out_of_alphabet",
        )
        corrupted_index_sets: set[tuple[int, ...]] = set()
        for prob, seen_ids in zip(probs, rec.seen, strict=True):
            prefix_len = len(prob.alphabet) + len(prob.x) + 5
            parsed_alpha, parsed_x, parsed_off = parse_prompt_prefix(
                seen_ids[:prefix_len]
            )
            assert parsed_alpha == prob.alphabet
            assert parsed_x == prob.x
            assert parsed_off == prob.offset
            clean_prefix = tuple(
                reference_step(prob.alphabet, prob.x, j, offset=prob.offset)[0]
                for j in range(4)
            )
            seen_prefix = seen_ids[prefix_len:]
            assert len(seen_prefix) == 4
            diff_positions = tuple(
                j
                for j, (a, b) in enumerate(zip(clean_prefix, seen_prefix, strict=True))
                if a != b
            )
            assert len(diff_positions) == 2
            corrupted_index_sets.add(diff_positions)
            # OUT_OF_ALPHABET stays strictly inside decimal_pool \ prob.alphabet.
            outside = set(decimal_pool) - set(prob.alphabet)
            for j in diff_positions:
                assert seen_prefix[j] in outside
        assert len(corrupted_index_sets) > 1

    # 3. Full-pool alphabet raises ValueError on OUT_OF_ALPHABET in both probe helpers.
    full_dec_probs = list(
        itertools.islice(
            iter_problems(
                alphabet_size=10,
                offsets=(1,),
                x_length=3,
                symbol_pool=decimal_pool,
                seed=7,
            ),
            2,
        )
    )
    for eval_fn, model_cls in (
        (evaluate_output_corruption_ar, _RecorderArModel),
        (evaluate_output_corruption_cls, _RecorderClsModel),
    ):
        with pytest.raises(ValueError, match="requires alphabet size < 10"):
            eval_fn(
                model_cls(),  # ty: ignore[invalid-argument-type]
                full_dec_probs,
                step_k=2,
                corrupt_positions=(0,),
                corruption_type=OutputCorruptionType.OUT_OF_ALPHABET,
                include_offset=False,
                symbol_pool=decimal_pool,
                num_problems=2,
            )


def test_evaluate_ar_metrics_and_validation():
    seed_everything(0)
    model = Transformer(
        head_type=HeadType.SUBSPACE_LM,
        n_layers=1,
        n_heads=4,
        d_ff=32,
        use_token_type=False,
        d_position=0,
        d_scratch=24,
    )
    dataset = SuccessorArDataset(alphabet_size=4, x_length=2, seed=99)
    real_items = list(itertools.islice(dataset, 4))
    m_b1 = evaluate_ar(model, real_items, num_problems=4, batch_size=1)
    m_b3 = evaluate_ar(model, real_items, num_problems=4, batch_size=3)
    assert m_b1 == m_b3
    assert 0.0 <= m_b3.exact_match <= 1.0
    assert 0.0 <= m_b3.step_accuracy <= 1.0
    assert 0.0 <= m_b3.halt_accuracy <= 1.0

    # Verify KV-cached `evaluate_ar` rollout matches uncached `greedy_generate_ar`.
    from experiments.successor.variants.ar.evaluation import (
        _rollout_ar_chunk,
        _slice_prefix_example,
    )

    prefixes = [
        _slice_prefix_example(it.example, len(it.example) - 2) for it in real_items
    ]
    cached = _rollout_ar_chunk(
        model, prefixes, [3] * len(real_items), device=model.device
    )
    for it, cached_tokens in zip(real_items, cached, strict=True):
        alphabet, x, _ = _parse_example_input_ids(it.example.input_ids)
        uncached_tokens = greedy_generate_ar(model, alphabet, x)
        assert cached_tokens == uncached_tokens

    # Verify exact_match, step_accuracy (per L step), and halt_accuracy (per problem)
    # across 3 problems of L = 2 (targets of length L + 1 = 3):
    # - Problem 0: perfect [o_0, o_1, EOS] -> EM=True, steps=2/2, halt=True
    # - Problem 1: [o_0, wrong_non_eos, wrong_non_eos] -> EM=False, steps=1/2, halt=False
    # - Problem 2: premature [EOS, o_1, EOS] -> stops at k=0 (`E-3`) -> EM=False, steps=0/2, halt=False
    items = list(itertools.islice(dataset, 3))
    ar_table: dict[tuple[tuple[int, ...], tuple[int, ...]], list[int]] = {}
    for idx, item in enumerate(items):
        alphabet, x, _ = _parse_example_input_ids(item.example.input_ids)
        t = [tok for tok in item.labels if isinstance(tok, int) and tok != IGNORE_INDEX]
        if idx == 0:
            ar_table[(alphabet, x)] = t
        elif idx == 1:
            ar_table[(alphabet, x)] = [t[0], (t[1] + 1) % 4, ord("0")]
        else:
            ar_table[(alphabet, x)] = [
                int(SpecialToken.EOS),
                t[1],
                int(SpecialToken.EOS),
            ]

    class _BatchArModel:
        training = True
        device = torch.device("cpu")

        def eval(self):
            self.training = False
            return self

        def __call__(
            self, input_ids, lengths=None, token_type_ids=None, position_ids=None
        ):
            assert lengths is not None
            b_sz, seq_len = input_ids.shape
            logits = torch.zeros(b_sz, seq_len, VOCAB_SIZE)
            for b in range(b_sz):
                n = int(lengths[b].item())
                alphabet, x, output = _parse_example_input_ids(
                    input_ids[b, :n].tolist()
                )
                tok = ar_table[(alphabet, x)][len(output)]
                logits[b, n - 1, tok] = 10.0
            return logits

    custom_b1 = evaluate_ar(
        _BatchArModel(),  # ty: ignore[invalid-argument-type]
        items,
        num_problems=3,
        batch_size=1,
    )
    custom_b2 = evaluate_ar(
        _BatchArModel(),  # ty: ignore[invalid-argument-type]
        items,
        num_problems=3,
        batch_size=2,
    )
    assert custom_b1 == custom_b2
    assert custom_b2.exact_match == pytest.approx(1 / 3)
    assert custom_b2.step_accuracy == pytest.approx(3 / 6)
    assert custom_b2.halt_accuracy == pytest.approx(1 / 3)

    # Verify `wrap_around_accuracy` in `evaluate_ar`: two wrap-around steps (`'3' -> '0'`),
    # one solved and one missed after premature EOS on problem 1.
    wrap_p0_ex = build_example(b"0123", b"31", b"02")
    wrap_p0 = LabelledExample(
        example=wrap_p0_ex,
        labels=(IGNORE_INDEX,) * (len(wrap_p0_ex) - 3)
        + (ord("0"), ord("2"), int(SpecialToken.EOS)),
    )
    wrap_p1_ex = build_example(b"0123", b"13", b"20")
    wrap_p1 = LabelledExample(
        example=wrap_p1_ex,
        labels=(IGNORE_INDEX,) * (len(wrap_p1_ex) - 3)
        + (ord("2"), ord("0"), int(SpecialToken.EOS)),
    )
    ar_table[(tuple(b"0123"), tuple(b"31"))] = [
        ord("0"),
        ord("2"),
        int(SpecialToken.EOS),
    ]
    ar_table[(tuple(b"0123"), tuple(b"13"))] = [
        int(SpecialToken.EOS),
        ord("0"),
        int(SpecialToken.EOS),
    ]
    m_ar_wrap = evaluate_ar(
        _BatchArModel(),  # ty: ignore[invalid-argument-type]
        [wrap_p0, wrap_p1],
        num_problems=2,
        batch_size=2,
    )
    assert m_ar_wrap.wrap_around_accuracy == pytest.approx(0.5)

    with pytest.raises(ValueError, match="num_problems must be >= 1"):
        evaluate_ar(model, dataset, num_problems=0)
    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        evaluate_ar(model, dataset, num_problems=1, batch_size=0)
    with pytest.raises(ValueError, match="dataset exhausted early"):
        evaluate_ar(model, [], num_problems=1)

    # `_validate_ar_item` error branches + wrong head type rejection
    ex_ar = build_example(b"01", b"01", b"1", embedding_mode=EmbeddingMode.NOPE)
    with pytest.raises(ValueError, match="expected per-position labels"):
        evaluate_ar(
            model,
            [LabelledExample(example=ex_ar, labels=(ord("1"), int(SpecialToken.EOS)))],
            num_problems=1,
        )
    with pytest.raises(ValueError, match="expected non-ignored AR target length >= 2"):
        evaluate_ar(
            model,
            [
                LabelledExample(
                    example=ex_ar,
                    labels=(IGNORE_INDEX,) * (len(ex_ar) - 1)
                    + (int(SpecialToken.EOS),),
                )
            ],
            num_problems=1,
        )
    with pytest.raises(ValueError, match="expected final AR target token to be EOS"):
        evaluate_ar(
            model,
            [
                LabelledExample(
                    example=ex_ar,
                    labels=(IGNORE_INDEX,) * (len(ex_ar) - 2) + (ord("1"), ord("0")),
                )
            ],
            num_problems=1,
        )
    with pytest.raises(ValueError, match="unexpected EOS at non-final target step"):
        evaluate_ar(
            model,
            [
                LabelledExample(
                    example=ex_ar,
                    labels=(IGNORE_INDEX,) * (len(ex_ar) - 2)
                    + (int(SpecialToken.EOS), int(SpecialToken.EOS)),
                )
            ],
            num_problems=1,
        )
    # Non-integer labels and non-contiguous label masks
    with pytest.raises(TypeError, match="expected integer per-position labels"):
        evaluate_ar(
            model,
            [
                LabelledExample(
                    example=ex_ar,
                    labels=((IGNORE_INDEX, IGNORE_INDEX),) * len(ex_ar),
                )
            ],
            num_problems=1,
        )
    with pytest.raises(ValueError, match="contiguous suffix"):
        evaluate_ar(
            model,
            [
                LabelledExample(
                    example=ex_ar,
                    labels=(ord("1"),)
                    + (IGNORE_INDEX,) * (len(ex_ar) - 3)
                    + (ord("0"), int(SpecialToken.EOS)),
                )
            ],
            num_problems=1,
        )
    with pytest.raises(ValueError, match="contiguous suffix"):
        evaluate_ar(
            model,
            [
                LabelledExample(
                    example=ex_ar,
                    labels=(IGNORE_INDEX,) * (len(ex_ar) - 3)
                    + (ord("1"), int(SpecialToken.EOS), IGNORE_INDEX),
                )
            ],
            num_problems=1,
        )
    # n_steps != len(x) (both fewer and more target steps than len(x))
    ex_ar_short = build_example(
        b"0123", b"130", b"2", embedding_mode=EmbeddingMode.NOPE
    )
    with pytest.raises(ValueError, match="expected 3 AR symbol targets matching len"):
        evaluate_ar(
            model,
            [
                LabelledExample(
                    example=ex_ar_short,
                    labels=(IGNORE_INDEX,) * (len(ex_ar_short) - 2)
                    + (ord("2"), int(SpecialToken.EOS)),
                )
            ],
            num_problems=1,
        )
    ex_ar_long = build_example(b"0123", b"1", b"201", embedding_mode=EmbeddingMode.NOPE)
    with pytest.raises(ValueError, match="expected 1 AR symbol targets matching len"):
        evaluate_ar(
            model,
            [
                LabelledExample(
                    example=ex_ar_long,
                    labels=(IGNORE_INDEX,) * (len(ex_ar_long) - 4)
                    + (ord("2"), ord("0"), ord("1"), int(SpecialToken.EOS)),
                )
            ],
            num_problems=1,
        )
    # Hand-constructed Example with out-of-alphabet x[1] raises ValueError (not KeyError)
    bad_x_ar = Example(
        input_ids=(
            int(SpecialToken.BOS),
            ord("0"),
            ord("1"),
            int(SpecialToken.SEP),
            ord("0"),
            ord("9"),
            int(SpecialToken.SEP),
            ord("1"),
            ord("0"),
        )
    )
    with pytest.raises(ValueError, match="position 1 not found in prompt alphabet"):
        evaluate_ar(
            model,
            [
                LabelledExample(
                    example=bad_x_ar,
                    labels=(IGNORE_INDEX,) * 6
                    + (ord("1"), ord("0"), int(SpecialToken.EOS)),
                )
            ],
            num_problems=1,
        )

    cls_model = Transformer(
        head_type=HeadType.PARALLEL_CLASSIFICATION,
        num_classes=(VOCAB_SIZE, VOCAB_SIZE),
        n_layers=1,
        n_heads=4,
        d_ff=32,
        use_token_type=False,
        d_position=0,
        d_scratch=24,
    )
    with pytest.raises(ValueError, match="SubspaceLMHead"):
        evaluate_ar(cls_model, dataset, num_problems=1)
    with pytest.raises(ValueError, match="SubspaceLMHead"):
        greedy_generate_ar(cls_model, b"01", b"0")

    # Mixed-length `ar` items (`L = 1, 2, 4`) collated in a single batch match `batch_size=1`
    mixed_ar = [
        next(iter(SuccessorArDataset(alphabet_size=3, x_length=1, seed=1))),
        next(iter(SuccessorArDataset(alphabet_size=4, x_length=2, seed=2))),
        next(iter(SuccessorArDataset(alphabet_size=5, x_length=4, seed=3))),
    ]
    assert evaluate_ar(model, mixed_ar, num_problems=3, batch_size=1) == evaluate_ar(
        model, mixed_ar, num_problems=3, batch_size=3
    )


@pytest.mark.parametrize("embedding_mode", list(EmbeddingMode))
def test_partially_trained_cls_transformer_exact_match_matches_rollout(
    embedding_mode: EmbeddingMode,
):
    from yessir.alphabet import SymbolSet
    from yessir.training import train

    seed_everything(7)
    symbols = SymbolSet.DECIMAL[:3]
    use_tt = embedding_mode != EmbeddingMode.NOPE
    d_pos = 8 if embedding_mode == EmbeddingMode.TOKEN_TYPE_PE else 0
    model = Transformer(
        head_type=HeadType.PARALLEL_CLASSIFICATION,
        num_classes=(VOCAB_SIZE, VOCAB_SIZE),
        n_layers=2,
        n_heads=4,
        d_ff=32,
        use_token_type=use_tt,
        d_position=d_pos,
        d_scratch=8,
    )
    train(
        model,
        SuccessorClsDataset(
            alphabet_size=3,
            x_length=2,
            symbols=symbols,
            embedding_mode=embedding_mode,
            seed=7,
        ),
        max_steps=35,
        batch_size=8,
        lr=2e-3,
    )
    eval_items = list(
        itertools.islice(
            SuccessorClsDataset(
                alphabet_size=3,
                x_length=2,
                symbols=symbols,
                embedding_mode=embedding_mode,
                seed=99,
            ),
            40,
        )
    )
    metrics = evaluate_cls(model, eval_items, num_problems=40, batch_size=7)
    assert 0.0 < metrics.exact_match < 1.0
    assert metrics == evaluate_cls(model, eval_items, num_problems=40, batch_size=1)

    from experiments.successor.variants.cls.evaluation import (
        _rollout_cls_chunk,
        _slice_prefix_example,
        _validate_cls_item,
    )

    rollout_matches = 0
    for start in range(0, len(eval_items), 7):
        chunk = eval_items[start : start + 7]
        targets = [_validate_cls_item(it) for it in chunk]
        prefixes = [
            _slice_prefix_example(it.example, len(it.example) - len(tgt) + 1)
            for it, tgt in zip(chunk, targets, strict=True)
        ]
        batched_rollouts = _rollout_cls_chunk(
            model,
            prefixes,
            [len(tgt) for tgt in targets],
            device=model.device,
        )
        for item, expected, batched in zip(
            chunk, targets, batched_rollouts, strict=True
        ):
            alphabet, x, _ = _parse_example_input_ids(item.example.input_ids)
            single_rollout = greedy_generate_cls(
                model, alphabet, x, embedding_mode=embedding_mode
            )
            assert batched == single_rollout
            single_metrics = evaluate_cls(model, [item], num_problems=1, batch_size=1)
            is_match = single_rollout == expected
            assert single_metrics.exact_match == (1.0 if is_match else 0.0)
            if is_match:
                rollout_matches += 1
    assert rollout_matches / len(eval_items) == pytest.approx(metrics.exact_match)


def test_partially_trained_ar_transformer_exact_match_matches_rollout():
    from yessir.alphabet import SymbolSet
    from yessir.training import train

    seed_everything(7)
    symbols = SymbolSet.DECIMAL[:3]
    model = Transformer(
        head_type=HeadType.SUBSPACE_LM,
        n_layers=2,
        n_heads=4,
        d_ff=32,
        use_token_type=False,
        d_position=0,
        d_scratch=16,
    )
    train(
        model,
        SuccessorArDataset(alphabet_size=3, x_length=2, symbols=symbols, seed=7),
        max_steps=45,
        batch_size=8,
        lr=2e-3,
    )
    eval_items = list(
        itertools.islice(
            SuccessorArDataset(alphabet_size=3, x_length=2, symbols=symbols, seed=99),
            40,
        )
    )
    metrics = evaluate_ar(model, eval_items, num_problems=40, batch_size=7)
    assert 0.0 < metrics.exact_match < 1.0
    assert metrics == evaluate_ar(model, eval_items, num_problems=40, batch_size=1)

    from experiments.successor.variants.ar.evaluation import (
        _rollout_ar_chunk,
        _validate_ar_item,
    )
    from experiments.successor.variants.ar.evaluation import (
        _slice_prefix_example as _slice_ar_prefix,
    )

    rollout_matches = 0
    for start in range(0, len(eval_items), 7):
        chunk = eval_items[start : start + 7]
        targets = [_validate_ar_item(it) for it in chunk]
        prefixes = [
            _slice_ar_prefix(it.example, len(it.example) - len(tgt) + 1)
            for it, tgt in zip(chunk, targets, strict=True)
        ]
        batched_rollouts = _rollout_ar_chunk(
            model,
            prefixes,
            [len(tgt) for tgt in targets],
            device=model.device,
        )
        for item, expected, batched in zip(
            chunk, targets, batched_rollouts, strict=True
        ):
            alphabet, x, _ = _parse_example_input_ids(item.example.input_ids)
            single_rollout = greedy_generate_ar(model, alphabet, x)
            assert batched == single_rollout
            single_metrics = evaluate_ar(model, [item], num_problems=1, batch_size=1)
            is_match = single_rollout == expected
            assert single_metrics.exact_match == (1.0 if is_match else 0.0)
            if is_match:
                rollout_matches += 1
    assert rollout_matches / len(eval_items) == pytest.approx(metrics.exact_match)
