# 35 - QPINN Kähler TTN Integration

## Overview
**Quantum Physics-Informed Neural Networks (QPINN) with Kähler geometry**, integrated with the Tree Tensor Network portfolio framework. Extends standard PINNs to complex (holomorphic) manifolds using Kähler differential geometry, enabling richer representations of quantum state spaces.

## Directory Structure
```
35 - QPINN Kahler TTN Integration/
├── run_qpinn_vs_ttn.py     - Main comparison script
├── qpinn/                   - QPINN module (shared with folder 36)
├── outputs/                 - Generated results
└── __pycache__/             - Python cache
```

## Files
| File | Description |
|------|-------------|
| `run_qpinn_vs_ttn.py` | QPINN vs. TTN comparison runner (~2.9 KB) |
| `qpinn/` | Kähler PINN module (network architecture, loss functions) |
| `outputs/` | Results: weights, metrics, plots |

## Method

### Kähler Geometry
A **Kähler manifold** is a complex manifold equipped with a Hermitian metric compatible with the complex structure. The Kähler potential K defines:
- **Kähler metric**: `g_{ij̄} = ∂²K / ∂z_i ∂z̄_j`
- **Kähler form**: `ω = i ∂∂̄ K`

### QPINN Loss with Kähler Regularization
```
L_total = L_pde + λ_norm L_norm + λ_orth L_orth + λ_K L_Kähler
```

where:
```
L_Kähler = ‖K - log det(S)‖²
```
enforces consistency between the learned metric and the natural Kähler structure.

### Integration with TTN
- QPINN provides the local state ansatz at each TTN leaf
- TTN handles multi-scale contraction
- Kähler structure regularizes the complex-valued TTN parameters

## Comparison
`run_qpinn_vs_ttn.py` runs both QPINN and standard TTN on the same portfolio problem and outputs side-by-side metrics.

## Dependencies
- `torch` (with CUDA)
- `numpy`
- Shared `qpinn` module (see folder 36)

## Usage
```bash
python run_qpinn_vs_ttn.py
```
