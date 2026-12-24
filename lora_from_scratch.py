"""
Day 17: LoRA (Low-Rank Adaptation) From Scratch — Pure Python.

Shows the core mechanics of LoRA with zero heavy dependencies:
1. Frozen base table W stays untouched (zero gradients / zero Adam states).
2. Two skinny strips A (funnel: d_in -> r) and B (expander: r -> d_out) sit beside W.
3. A starts random, B starts at ALL ZEROS -> step-0 output matches frozen W exactly.
4. During training, we run (x @ A) @ B to avoid ever building a giant d_in x d_out matrix.
5. After training, we merge W_new = W + (A @ B) once for zero extra serving latency.
"""

import random


def matvec(x, M):
    """Multiply 1D vector x (len d_in) by 2D matrix M (d_in x d_out) -> len d_out."""
    d_in = len(M)
    d_out = len(M[0])
    out = [0.0] * d_out
    for j in range(d_out):
        total = 0.0
        for i in range(d_in):
            total += x[i] * M[i][j]
        out[j] = total
    return out


def matmul(A, B):
    """Multiply 2D matrix A (m x r) by 2D matrix B (r x n) -> (m x n)."""
    m = len(A)
    r = len(A[0])
    n = len(B[0])
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        for j in range(n):
            total = 0.0
            for k in range(r):
                total += A[i][k] * B[k][j]
            out[i][j] = total
    return out


class LoRALayer:
    """A frozen linear layer W paired with trainable low-rank strips A and B."""

    def __init__(self, W, rank=1, alpha=1.0, seed=42):
        # W has shape (d_in, d_out) and stays FROZEN during training
        self.W = [row[:] for row in W]
        self.d_in = len(W)
        self.d_out = len(W[0])
        self.rank = rank
        self.scale = alpha / rank

        rng = random.Random(seed)
        # A (funnel: d_in x r) starts with small random numbers
        self.A = [[rng.gauss(0.0, 0.1) for _ in range(rank)] for _ in range(self.d_in)]
        # B (expander: r x d_out) starts at ALL ZEROS so step-0 patch = 0
        self.B = [[0.0 for _ in range(self.d_out)] for _ in range(rank)]

    def forward_base(self, x):
        """Frozen path only: x @ W."""
        return matvec(x, self.W)

    def forward(self, x):
        """Training forward pass: (x @ W) + scale * ((x @ A) @ B)."""
        base_out = matvec(x, self.W)
        # Order 2: squeeze x through funnel A (d_in -> r), then expand via B (r -> d_out)
        hidden = matvec(x, self.A)
        patch_out = matvec(hidden, self.B)
        return [base_out[j] + self.scale * patch_out[j] for j in range(self.d_out)]

    def merged_weights(self):
        """After training: bake W_new = W + scale * (A @ B) once for zero serving latency."""
        delta = matmul(self.A, self.B)
        return [
            [self.W[i][j] + self.scale * delta[i][j] for j in range(self.d_out)]
            for i in range(self.d_in)
        ]

    def forward_merged(self, x):
        """Production serving pass using the single merged table W_new."""
        return matvec(x, self.merged_weights())


def parameter_counts(d_in, d_out, rank):
    """Compare Full Fine-Tuning vs. LoRA trainable parameter counts."""
    full = d_in * d_out
    lora = (d_in * rank) + (rank * d_out)
    return full, lora, full / lora


def demo():
    print("=== 1. Hand-Worked 3x3 Example (Rank r=1) ===")
    # Same 3x3 frozen table W from our walkthrough (columns: [2,1,0], [0,3,1], [1,0,4])
    W = [
        [2.0, 0.0, 1.0],
        [1.0, 3.0, 0.0],
        [0.0, 1.0, 4.0],
    ]
    x = [1.0, 2.0, 0.0]

    layer = LoRALayer(W, rank=1, alpha=1.0)
    print(f"Input x                : {x}")
    print(f"Frozen W(x)            : {layer.forward_base(x)}")
    print(f"Step-0 LoRA(x) (B=0)   : {layer.forward(x)}  <-- exact match at step 0!")

    # Set A=[1,0,0]^T and trained B=[1,0,2] to hit target [5, 6, 3]
    layer.A = [[1.0], [0.0], [0.0]]
    layer.B = [[1.0, 0.0, 2.0]]
    print(f"Trained LoRA(x)        : {layer.forward(x)}  <-- hits [5, 6, 3] without editing W!")
    print(f"Merged serving W_new(x): {layer.forward_merged(x)}  <-- identical with 0 extra latency!")

    print("\n=== 2. Real LLM Layer Compression (4096 x 4096) ===")
    for r in [1, 4, 8, 16]:
        full, lora, ratio = parameter_counts(4096, 4096, r)
        print(f"  rank={r:2d} | Full: {full:,} | LoRA: {lora:,} ({ratio:6.1f}x smaller)")


if __name__ == "__main__":
    demo()
