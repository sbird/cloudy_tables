# HI ionising rate in the self-shielded cloudy tables

Notes on a discrepancy between `ion_out_photo_atten` and the Rahmati 2013 fitting formula, and how to
fix it. Found December 2026. Densities are hydrogen number densities, n_H, in cm^-3.

## Summary

The HI fraction in `ion_out_photo_atten` is much lower than the Rahmati formula around the self-shielding
threshold. At z=3 and T=10^4 K, gas is half neutral at n_H = 0.061 in the table and at 0.022 in the formula.

The cause is how the UVB is attenuated in `gen_cloudy_uvb_shape_atten` (`make_cloudy_input.py`). It is not
the parser, the interpolation, the gas to hydrogen density conversion, or cloudy itself.

**Status:** option 1 is written, as `match_rate=True`, but cloudy has not been run with it. It is off by default,
and the saved tables still have the original attenuation. See "Option 1" below for what to do next.

## Cause

Rahmati et al. give the reduction in the total HI photoionisation rate, integrated over frequency:

    A(n_H, T) = Gamma(n_H, T) / Gamma_UVB
              = 0.98 (1 + (n_H/n_SSh)^1.64)^-2.28 + 0.02 (1 + n_H/n_SSh)^-0.84

This is `UVBAtten.atten(log10 n_H, log10 T)` here, and `GasProperties._photo_rate` in fake_spectra.

`gen_cloudy_uvb_shape_atten` multiplies the UVB at each frequency nu above 13.6 eV by

    A(n_H * sigma(nu) / sigma(13.6 eV), T)

where sigma is the HI cross-section. This equals A(n_H, T) at 13.6 eV, but is larger at all higher
frequencies, as sigma falls roughly as nu^-3. The integrated rate is therefore always above the Rahmati rate.

## Evidence

z=3, T=10^4 K. "Input" is the rate found by integrating the spectrum in the saved `cloudy_param.in` files.

| log n_H | Gamma/Gamma_UVB Rahmati | Gamma/Gamma_UVB input | HI Rahmati | HI from input rate | HI cloudy |
|---|---|---|---|---|---|
| -3.0 | 0.855 | 0.93 | 0.000908 | 0.000837 | 0.00091 |
| -2.4 | 0.309 | 0.591 | 0.00981 | 0.0052 | 0.00553 |
| -2.0 | 0.0469 | 0.261 | 0.126 | 0.0282 | 0.0298 |
| -1.6 | 0.00643 | 0.0873 | 0.567 | 0.159 | 0.166 |
| -1.2 | 0.0023 | 0.0246 | 0.804 | 0.499 | 0.518 |
| -1.0 | 0.00156 | 0.012 | 0.867 | 0.677 | 0.697 |
| 0.0 | 0.000232 | 0.000582 | 0.981 | 0.972 | 0.971 |

* "HI from input rate" puts the input rate into the Rahmati equilibrium equation (their eq. A8,
  `GasProperties._neutral_fraction`). It agrees with cloudy to about 10%, so the rate explains the discrepancy.
* Without attenuation, `ion_out_no_atten` and the same equation agree to about 15%.
* The UVB normalisation is right: integrating the z=3 file gives 5.51e-13 /s, and fake_spectra has 5.53e-13.
* The current code reproduces the saved `cloudy_param.in` that was checked (z=3, log n_H=-1, log T=4).

The ratio of the input rate to the Rahmati rate, at its worst, and the density where gas is half neutral
(T=10^4 K, both calculated from the equations, not from cloudy):

| z | Worst ratio, now | Worst ratio, option 2 | Half neutral: Rahmati | now | option 2 |
|---|---|---|---|---|---|
| 0 | 9.9 | 2.4 | 0.00257 | 0.00596 | 0.00342 |
| 3 | 14.0 | 3.0 | 0.0216 | 0.0633 | 0.0327 |
| 5 | 16.1 | 3.1 | 0.0158 | 0.0494 | 0.0241 |

## What is affected

* Metal ions in `ion_out_photo_atten` at n_H above about 10^-3 (z=3) may be affected, as the gas sees too
  many ionising photons. The size of this has NOT been measured. Check SiII and CII in dense gas first.
* HI in fake_spectra is not affected: it does not use these tables.
* `ion_out_no_atten` is not affected. `ion_out` and `ion_out_double` have not been checked.

## Options

Rahmati's formula does not say how the attenuation depends on frequency, so every option is an approximation.

### Option 1: match the integrated rate (recommended)

Keep the frequency dependence, but shift the density so that the integrated rate is right. Attenuate by

    A(10^s * n_H * sigma(nu) / sigma(13.6 eV), T)

and for each n_H, T and z find the s which gives

    integral( J sigma/(h nu) A(10^s n_H sigma/sigma(13.6 eV), T) dnu ) = A(n_H, T) * integral( J sigma/(h nu) dnu )

with both integrals from 13.6 eV. The left side falls as s increases, and s=0 (the present code) is always too
high, so there is one root with s >= 0 and `scipy.optimize.brentq` will find it. Do the integral on a finer
grid than the UVB file, interpolating log J against log nu, which is what cloudy does.

The side effect is that photons near 13.6 eV are attenuated more than the Rahmati factor.

**This is implemented** in `atten_uvb_table` (`make_cloudy_input.py`), used when `match_rate=True` is given to
`gen_cloudy_uvb_shape_atten`, `output_cloudy_config`, `gen_density` or `make_tables`. Checked without cloudy:

* The integrated rate is within 1e-6 of Rahmati for z=0-7, over a subset of the density and temperature grid.
* With this rate the equilibrium equation gives half neutral at n_H = 0.0216 (z=3, 10^4 K), the Rahmati value.
* With `match_rate=False` the code reproduces 150 saved `ion_out_photo_atten` inputs, chosen at random.
* `testAttenuatedRate` in `test_cloudy.py` checks the rate. It is skipped if fake_spectra is not installed.

Change in the UVB given to cloudy, as log10(new/old) at z=3 and T=10^4 K. The energies are near the ionisation
thresholds of HI, SiII, CII, SiIII, CIII, HeII and OV:

| log n_H | 13.7 eV | 16.35 eV | 24.4 eV | 33.5 eV | 47.9 eV | 54.4 eV | 113.9 eV |
|---|---|---|---|---|---|---|---|
| -3.2 | -0.04 | -0.02 | 0 | 0 | 0 | 0 | 0 |
| -2.4 | -0.64 | -0.44 | -0.11 | -0.03 | 0 | 0 | 0 |
| -2.0 | -1.14 | -1.34 | -0.90 | -0.34 | -0.07 | -0.04 | 0 |
| -1.6 | -0.76 | -0.99 | -1.61 | -1.30 | -0.49 | -0.30 | -0.01 |
| -0.8 | -0.43 | -0.43 | -0.49 | -0.89 | -1.16 | -0.99 | -0.07 |
| 0.0 | -0.39 | -0.39 | -0.38 | -0.38 | -0.47 | -0.60 | -0.61 |

So SiII and CII should become more common in gas with n_H above about 0.003, and the higher ions less so.

Next steps, with `cloudy.exe` in this directory. First a small set of 40 models in a new directory:

```python
import numpy as np
import make_cloudy_input as mc
for hden in np.arange(-7., 4., 0.2)[18:38]:    #log n_H = -3.4 to 0.4
    mc.gen_density(hden, tdir="ion_out_match_rate", rrange=[3], trange=[4., 4.5], match_rate=True)
```

Compare these with `ion_out_photo_atten`, as described in "Checking a fix", using `convert_cloudy.convert_single_file`
and `convert_cloudy.grid_dir`. (`CloudyTable` needs the full grid.) If the change matters, run the full set with
`mc.make_tables(tdir="ion_out_match_rate", match_rate=True)`. This skips models which have already been run.
To use the new tables, give the directory to `CloudyTable`, or change `cloudy_dir` in `convert_cloudy.py`.

### Option 2: use the average cross-section

Replace `photocs.hyd.photo(13.6)` with the grey (UVB averaged) cross-section, `UVB.gray_opac`, when
calculating `hics` in `gen_cloudy_uvb_shape_atten`. This is about 0.34 sigma(13.6 eV) at z=3.
It needs no root finding, but is a partial fix: see the table above. `hics` is then larger than one near 13.6 eV,
which is intended.

### Option 3: leave the tables and document it

Change no code. Say in the `gen_cloudy_uvb_shape_atten` docstring and the README that the Rahmati factor is
applied at 13.6 eV, so the integrated HI rate is up to about 15 times the Rahmati rate near the self-shielding
threshold, and that HI should be taken from the Rahmati formula, not from these tables.

## Things to know before changing this

* `make_cloudy_input.py` needs fake_spectra. If it is not installed, put a checkout on `PYTHONPATH`. On the
  machine where this was written there is one in `~/codes/flux_extractor`.
* Run from the repository directory: `UVB_tables`, `cloudy.exe` and the output directories are relative paths.
* **Write new models to a new directory.** `gen_density` rewrites `cloudy_param.in` every time, but skips running
  cloudy if `ionization.dat` exists. Using `ion_out_photo_atten` again would leave new inputs next to old results.
* Likewise `CloudyTable` uses `cloudy_table.npz` if it exists. Delete it to make it read the raw output again.
* The raw output (`ion_out*/zz*`) is not in git, so do not overwrite or delete it.
* A full set is 8 redshifts x 55 densities x 112 temperatures = 49280 cloudy models.
* Use the cloudy version which made the existing tables (the code comments say cloudy 13), or rerun
  some existing models first to find out how much the version changes.

## Checking a fix

Before running cloudy, check the input spectrum. The integrated rate should match Rahmati:

```python
import re
import numpy as np
import photocs
import make_cloudy_input as mc

def rate(uvb):
    """HI photoionisation rate in 1/s, for uvb[:,0] in Ryd and uvb[:,1] = log10(4 pi J)"""
    nu = np.geomspace(1, uvb[-1,0], 20000)
    flux = 10**np.interp(np.log(nu), np.log(uvb[:,0]), uvb[:,1])
    return np.trapezoid(flux*photocs.hyd.photo(13.6*nu)/(6.62607e-27*nu), nu)

(red, hden, temp) = (3, -1.6, 4.)
text = mc.gen_cloudy_uvb_shape_atten(mc.load_uvb_table(red), red, hden, temp)
pairs = re.findall(r"continue \(\s*(\S+)\s*,\s*(\S+)\s*\)", text)
#Remove the points which set the background to zero: one at the start and two at the end
uvb = np.array([[float(x) for x in pair] for pair in pairs[1:-2]])
print(rate(uvb)/rate(mc.load_uvb_table(red)), mc.UVBAtten(red, None).atten(hden, temp))
```

With the original code this prints 0.087 and 0.0064. With option 1 (`match_rate=True`) the two are equal. With option 2
they should be within a factor of about 3.

Then run a small set of cloudy models, eg, z=3, log T = 4 and 4.5, log n_H from -3.4 to 0.4:

1. HI should become half neutral near n_H = 0.022 at T=10^4 K (option 1), and agree with
   `GasProperties._neutral_fraction` to about 15%.
2. Compare CII, SiII, CIV, SiIV and OVI with `ion_out_photo_atten`. This measures how much the metals change,
   and so whether the full set is worth running.

## Related: abundances in the older models

The inputs in `ion_out_no_atten` for z=0-4, and all of `ion_out`, do not have the `abundances GASS10` line, so
used the default solar abundances of cloudy. `ion_out_no_atten` for z=5-7, and all of `ion_out_photo_atten` and
`ion_out_double`, do have it. The temperature is fixed, so the effect on ion fractions is probably small, but it
has not been measured. Remember this when comparing the attenuated and unattenuated tables.
