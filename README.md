# Silicon band structure (empirical pseudopotential method)

Computes the electronic band structure of silicon along the high-symmetry path L–Γ–X–W–K–Γ, and draws the first Brillouin zone of the FCC lattice with that path.

![Si band structure](si_band_structure.png)

## Method

- **Plane-wave basis:** 59 reciprocal-lattice vectors **G** with |G|² ≤ 15 (in units of (2π/a)²).
- **Hamiltonian:** kinetic energy ħ²|k + G|²/2m on the diagonal; off-diagonal terms V(|G − G′|²) · cos((G − G′)·τ).
- **Pseudopotential:** Cohen–Bergstresser symmetric form factors V₃ = −0.21 Ry, V₈ = 0.04 Ry, V₁₁ = 0.08 Ry, with lattice constant a = 5.431 Å.
- **Structure factor:** cos(G·τ) with τ = (a/8)(1,1,1) accounts for the two atoms in the diamond unit cell.
- **Bands:** the Hamiltonian is diagonalized at each k-point and the lowest 8 bands are kept. Energies are plotted relative to the valence-band maximum at Γ.

**Results:** an indirect gap of about 0.83 eV, with the conduction-band minimum about 85% of the way from Γ to X, and a valence-band width of about 12.7 eV. The model reproduces the main features of Si (an indirect gap with its minimum near X and a valence band about 12 eV wide), but it underestimates the measured gap of 1.12 eV. The result is converged with respect to the plane-wave cutoff.

## Run

```bash
pip install -r requirements.txt
python si_band_structure.py
```

## Reference

M. L. Cohen and T. K. Bergstresser, "Band Structures and Pseudopotential Form Factors for Fourteen Semiconductors of the Diamond and Zinc-blende Structures," *Phys. Rev.* **141**, 789 (1966).
