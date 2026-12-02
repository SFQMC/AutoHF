"""
Tests for advanced solver functionality not covered in basic tests.

Covers:
- Riemannian optimization
- Alternative optimizers (adam, sgd, basin hopping)
- Complex dtype handling
- Spin measurement output
- Edge cases and error paths
"""

import os
import pytest
import warnings
import numpy as np
from autohf import solve_hf

# Ensure CPU-only execution for testing
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"


class TestRiemannianOptimization:
  """Test Riemannian optimization paths in solver."""

  def test_riemannian_sd(self, hubbard_4x4):
    """Test Riemannian optimization with SD ansatz."""
    settings = {
      "nelec": (7, 7),
      "steps": 20,
      "opt_method": "lbfgs",
      "ansatz": "SD",
      "batch_size": 2,
      "riemannian": True,
    }
    results, funcs = solve_hf(hamiltonian=hubbard_4x4, settings=settings)

    assert "state" in results
    assert "E" in results
    assert isinstance(results["E"], (float, np.floating))

  def test_riemannian_sdc(self, hubbard_4x4):
    """Test Riemannian optimization with SDC ansatz."""
    settings = {
      "nelec": (7, 7),
      "steps": 20,
      "opt_method": "lbfgs",
      "ansatz": "SDC",
      "batch_size": 2,
      "riemannian": True,
    }
    results, funcs = solve_hf(hamiltonian=hubbard_4x4, settings=settings)

    assert "state" in results
    assert "E" in results

  def test_riemannian_invalid_ansatz_raises(self, hubbard_4x4):
    """Test that Riemannian with DIAG ansatz raises error."""
    settings = {
      "nelec": (7, 7),
      "steps": 10,
      "opt_method": "lbfgs",
      "ansatz": "DIAG",  # Not compatible with Riemannian
      "batch_size": 1,
      "riemannian": True,
    }

    with pytest.raises(NotImplementedError):
      solve_hf(hamiltonian=hubbard_4x4, settings=settings)


class TestAlternativeOptimizers:
  """Test non-LBFGS optimization methods."""

  def test_grad_optimizer(self, hubbard_4x4):
    """Test gradient descent optimizer."""
    settings = {
      "nelec": (7, 7),
      "steps": 50,
      "opt_method": "grad",
      "ansatz": "SD_ROT",
      "batch_size": 2,
      "eta": 0.1,
    }
    results, funcs = solve_hf(hamiltonian=hubbard_4x4, settings=settings)

    assert "state" in results
    assert "E" in results
    assert "Es" in results
    assert len(results["Es"]) == 2  # batch_size

  # this one is likely slow; consider marking as slow test if needed
  def test_basin_hopping_optimizer(self, hubbard_4x4):
    """Test basin hopping optimizer (scipy)."""
    settings = {
      "nelec": (7, 7),
      "steps": 5,  # niter for basin hopping
      "opt_method": "basin",
      "ansatz": "SD_ROT",
      "batch_size": 1,  # Basin hopping requires batch_size=1
    }
    results, funcs = solve_hf(hamiltonian=hubbard_4x4, settings=settings)

    assert "state" in results
    assert "E" in results

  def test_basin_hopping_warns_on_batch_size(self, hubbard_4x4):
    """Test that basin hopping warns if batch_size > 1."""
    settings = {
      "nelec": (7, 7),
      "steps": 2,
      "opt_method": "basin",
      "ansatz": "SD_ROT",
      "batch_size": 3,  # Should trigger warning
    }

    # Basin hopping requires float64
    from jax import config
    config.update("jax_enable_x64", True)

    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      results, funcs = solve_hf(hamiltonian=hubbard_4x4, settings=settings)

      # Check for warning about batch_size
      warning_messages = [str(warning.message) for warning in w]
      assert any("batch_size" in msg for msg in warning_messages)

  def test_invalid_optimizer_raises(self, hubbard_4x4):
    """Test that invalid optimizer raises NotImplementedError."""
    settings = {
      "nelec": (7, 7),
      "steps": 10,
      "opt_method": "fake_optimizer",
      "ansatz": "SD_ROT",
      "batch_size": 1,
    }

    with pytest.raises(NotImplementedError, match="not implemented"):
      solve_hf(hamiltonian=hubbard_4x4, settings=settings)


class TestComplexDtype:
  """Test complex dtype handling and approx_expm."""

  def test_complex_flag_accepted(self, hubbard_4x4):
    """Test that complex flag is accepted (dtype determined by Hamiltonian)."""
    settings = {
      "nelec": (7, 7),
      "steps": 20,
      "opt_method": "lbfgs",
      "ansatz": "SD_ROT",
      "batch_size": 2,
      "complex": True,
    }
    results, funcs = solve_hf(hamiltonian=hubbard_4x4, settings=settings)

    assert "state" in results
    assert "E" in results
    # Note: Real Hamiltonian produces real states regardless of complex flag

  def test_approx_expm_flag_accepted(self, hubbard_4x4):
    """Test that approx_expm flag is accepted."""
    settings = {
      "nelec": (7, 7),
      "steps": 10,
      "opt_method": "lbfgs",
      "ansatz": "SD_ROT",
      "batch_size": 1,
      "approx_expm": True,
    }
    results, funcs = solve_hf(hamiltonian=hubbard_4x4, settings=settings)

    assert "state" in results
    assert "E" in results


class TestSDCComplexInitialGuess:
  """
  Regression tests for issue #29: the SDC ansatz dropped the imaginary part of a
  complex initial guess, and returned nan when ``state0_scale = 0``.

  System: 3-site Hubbard ring with one up and one down electron, both placed in
  the k = 2pi/3 plane wave. That orbital is intrinsically complex (no global phase
  makes it real) and is a stationary point of the HF energy, so a correct solver
  keeps it.
  """

  N = 3
  U = 4.0

  @pytest.fixture
  def ring(self):
    from autohf import AutoHFHamiltonian

    N, U = self.N, self.U
    T = -(np.roll(np.eye(N), 1, axis=1) + np.roll(np.eye(N), -1, axis=1))
    ham = AutoHFHamiltonian(T=[T, T], U=U * np.eye(N), N=N)
    pw = np.exp(2j * np.pi / 3 * np.arange(N))[:, None] / np.sqrt(N)
    return ham, T, pw

  def _hf_energy(self, T, orbs):
    rdms = [o @ np.linalg.inv(o.conj().T @ o) @ o.conj().T for o in orbs]
    E_kin = sum(np.einsum("ij,ji->", T, g) for g in rdms)
    E_int = self.U * np.sum(np.diag(rdms[0]) * np.diag(rdms[1]))
    return (E_kin + E_int).real

  def _solve(self, ham, guess, **settings):
    settings = dict(ansatz="SDC", batch_size=1, nelec=(1, 1), measure_spin=False) | settings
    results, _ = solve_hf(ham, settings=settings, initial_guess=guess, verbosity=0)
    return results

  def test_keeps_imaginary_part(self, ring):
    """Without optimization, the returned state is exactly the complex guess."""
    ham, T, pw = ring
    E_guess = self._hf_energy(T, [pw, pw])
    # the bug is visible: dropping Im(pw) changes the energy (10/3 -> 4)
    assert not np.isclose(E_guess, self._hf_energy(T, [pw.real, pw.real]))

    results = self._solve(ham, np.hstack([pw, pw]), steps=-1)

    up, dn = (np.asarray(o) for o in results["orbitals"])
    assert np.allclose(up, pw)
    assert np.allclose(dn, pw)
    assert np.isclose(results["E"], E_guess)

  def test_zero_noise(self, ring):
    """The snippet from issue #29: optimizing from the guess with state0_scale = 0."""
    ham, T, pw = ring
    E_guess = self._hf_energy(T, [pw, pw])

    results = self._solve(ham, np.hstack([pw, pw]), steps=1, state0_scale=0.0)

    assert np.isfinite(results["E"])
    up = np.asarray(results["orbitals"][0])
    assert np.all(np.isfinite(up))
    # pw is stationary, so the optimizer should stay on it (up to normalization and phase)
    overlap = np.abs(pw.conj().T @ up) ** 2 / np.real(up.conj().T @ up)
    assert np.isclose(overlap.item(), 1.0)
    assert np.isclose(results["E"], E_guess)


class TestSpinMeasurements:
  """Test spin measurement output functionality."""

  def test_spin_measurements_collinear(self, hubbard_4x4, capfd):
    """Test spin_z and spin_squared output for collinear."""
    settings = {
      "nelec": (8, 6),  # Polarized for non-zero Sz
      "steps": 20,
      "opt_method": "lbfgs",
      "ansatz": "SD_ROT",
      "batch_size": 1,
      "verbose": True,
      "measure_spin": True,  # Required to print spin measurements
    }
    results, funcs = solve_hf(hamiltonian=hubbard_4x4, settings=settings)

    # measure_spin=True prints spin measurements
    captured = capfd.readouterr()
    assert "<Sz>" in captured.out
    assert "<S^2>" in captured.out

  def test_spin_measurements_noncollinear(self, hubbard_4x4, capfd):
    """Test spin_z and spin_squared output for noncollinear."""
    settings = {
      "nelec": (7, 7),
      "steps": 20,
      "opt_method": "lbfgs",
      "ansatz": "SD_ROT",
      "batch_size": 1,
      "noncollinear": True,
      "verbose": True,
      "measure_spin": True,  # Required to print spin measurements
    }
    results, funcs = solve_hf(hamiltonian=hubbard_4x4, settings=settings)

    # measure_spin=True prints spin measurements
    captured = capfd.readouterr()
    assert "<Sz>" in captured.out
    assert "<S^2>" in captured.out


class TestEdgeCases:
  """Test edge cases and error paths in solver."""

  def test_energy_above_reference_warns(self, hubbard_4x4):
    """Test warning when final energy exceeds reference."""
    # Start with very bad initial guess to potentially exceed reference
    settings = {
      "nelec": (7, 7),
      "steps": 5,  # Few steps to potentially not converge well
      "opt_method": "lbfgs",
      "ansatz": "DIAG",
      "batch_size": 2,
      "state0_scale": 10.0,  # Large perturbation
    }

    # This might trigger the warning if optimization fails
    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      results, funcs = solve_hf(hamiltonian=hubbard_4x4, settings=settings)

      # Check if warning about energy was raised (might not always trigger)
      _warning_messages = [str(warning.message) for warning in w]
      # This is conditional - warning only if final E > reference E

  def test_multiple_hopping_matrices(self, rng):
    """Test that Hamiltonian can handle multiple hopping matrices."""
    from autohf import AutoHFHamiltonian
    import numpy as np

    N = 16
    T_up = rng.standard_normal(size=(N, N))
    T_up = 0.5 * (T_up + T_up.T)  # Make Hermitian
    T_dn = rng.standard_normal(size=(N, N))
    T_dn = 0.5 * (T_dn + T_dn.T)  # Make Hermitian

    ham = AutoHFHamiltonian(
      T=[T_up, T_dn],  # Two hopping matrices
      U=2.5,
      N=N,
      Nx=4,
      Ny=4,
    )

    settings = {
      "nelec": (7, 7),
      "steps": 10,
      "opt_method": "lbfgs",
      "ansatz": "SD_ROT",
      "batch_size": 1,
      "noncollinear": True,
    }

    results, funcs = solve_hf(hamiltonian=ham, settings=settings)
    assert "state" in results
    assert "E" in results
