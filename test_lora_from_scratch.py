"""Unit tests for lora_from_scratch.py (each prints PASS or FAIL)."""

from lora_from_scratch import LoRALayer, parameter_counts


def assert_close(a, b, tol=1e-9, msg=""):
    assert len(a) == len(b), f"{msg}: length mismatch {len(a)} vs {len(b)}"
    for x, y in zip(a, b):
        assert abs(x - y) <= tol, f"{msg}: {x} != {y} (diff={abs(x-y)})"


def run_test(name, fn):
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except AssertionError as e:
        print(f"FAIL: {name} -> {e}")
        return False


def test_step_zero_matches_base():
    """Because B starts at 0, step-0 LoRA output must equal frozen W(x) exactly."""
    W = [[2.0, 0.0, 1.0], [1.0, 3.0, 0.0], [0.0, 1.0, 4.0]]
    x = [1.0, 2.0, -3.0]
    for r in [1, 2, 4]:
        layer = LoRALayer(W, rank=r, alpha=float(r))
        assert_close(layer.forward(x), layer.forward_base(x), msg=f"rank={r}")


def test_hand_worked_3x3_example():
    """Verify exact hand-worked walkthrough: [4, 6, 1] + [1, 0, 2] = [5, 6, 3]."""
    W = [[2.0, 0.0, 1.0], [1.0, 3.0, 0.0], [0.0, 1.0, 4.0]]
    x = [1.0, 2.0, 0.0]
    layer = LoRALayer(W, rank=1, alpha=1.0)
    assert_close(layer.forward_base(x), [4.0, 6.0, 1.0])
    layer.A = [[1.0], [0.0], [0.0]]
    layer.B = [[1.0, 0.0, 2.0]]
    assert_close(layer.forward(x), [5.0, 6.0, 3.0])
    # Frozen W itself must remain untouched
    assert_close(layer.forward_base(x), [4.0, 6.0, 1.0])


def test_merge_equivalence_multiple_ranks():
    """Merged serving W_new = W + (A @ B) must match unmerged (x @ A) @ B."""
    W = [[1.5, -2.0, 0.5, 3.0], [0.0, 1.0, -1.5, 2.0], [-0.5, 2.5, 1.0, -1.0]]
    x = [-2.0, 3.5, 1.0]
    for r in [1, 2, 4]:
        layer = LoRALayer(W, rank=r, alpha=2.0 * r, seed=r)
        # Give B non-zero trained values
        layer.B = [[(i + 1) * 0.25 - j * 0.1 for j in range(4)] for i in range(r)]
        assert_close(layer.forward(x), layer.forward_merged(x), msg=f"merge rank={r}")


def test_edge_cases_zeros_and_negatives():
    """All-zero input and negative weights should never break."""
    W = [[-1.0, -2.0], [-3.0, -4.0]]
    layer = LoRALayer(W, rank=1, alpha=1.0)
    layer.A = [[-0.5], [0.5]]
    layer.B = [[-2.0, 4.0]]
    assert_close(layer.forward([0.0, 0.0]), [0.0, 0.0])
    assert_close(layer.forward([-1.0, -1.0]), layer.forward_merged([-1.0, -1.0]))


def test_parameter_compression_ratios():
    """4096 x 4096 with rank=8 must be 256x smaller than full fine-tuning."""
    full, lora, ratio = parameter_counts(4096, 4096, 8)
    assert full == 16_777_216
    assert lora == 65_536
    assert abs(ratio - 256.0) < 1e-9


def main():
    tests = [
        ("Step-0 B=0 matches frozen base", test_step_zero_matches_base),
        ("Hand-worked 3x3 example ([4,6,1]+[1,0,2]=[5,6,3])", test_hand_worked_3x3_example),
        ("Merged W_new matches unmerged (x@A)@B across ranks", test_merge_equivalence_multiple_ranks),
        ("Edge cases (all-zero input & negative weights)", test_edge_cases_zeros_and_negatives),
        ("4096x4096 rank=8 is 256x smaller", test_parameter_compression_ratios),
    ]
    passed = sum(run_test(name, fn) for name, fn in tests)
    print(f"\nSummary: {passed}/{len(tests)} tests passed.")
    assert passed == len(tests)


if __name__ == "__main__":
    main()
