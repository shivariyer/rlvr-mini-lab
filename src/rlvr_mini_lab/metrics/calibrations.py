# This file defines metrics for evaluating AI-generated outputs.

import numpy as np

def pass_at_k(n: int, c: int, k: int) -> float:
    """
    param n: total number of samples
    param c: number of correct samples
    param k: k in pass@k

    pass_at_k computes the unbiased pass@k score, which represents
    the accuracy of AI-generated code in terms of the pass rate. If a
    model generates 'k' code samples, then pass@k is the fraction of
    samples that pass all the unit tests (i.e. is functionally correct).

    Directly computing pass@k as number of correct solutions divided
    by the total number of solutions can result in high variance.
    Therefore, we generate 'n' samples, where n >= k, and count the
    number of correct samples 'c'. Then, the pass@k metric is the
    unbiased estimator
    
    pass@k := Expectation of [1 - (n-c choose k) / (n choose k)]

    The expectation is over the solution space. The fraction represents:
    the probability of all the solutions being wrong in a sample of 'k'
    solutions. One minus that is the probability of at least one
    solution being correct i.e. pass@k.

    The expectation vanishes when computing from a finite number of
    samples:

    pass@k := \[ 1 - \{ \prod_{j=0}^{c-1} 1 - \frac{k}{n - j} \} \]

    Ref: "Evaluating Large Language Models Trained on Code", https://arxiv.org/pdf/2107.03374
    """

    if n - c < k:
        return 1.0

    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))
