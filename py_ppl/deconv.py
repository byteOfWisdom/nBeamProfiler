from skimage import restoration
import numpy as np
from scipy.signal import convolve2d as conv2
from scipy.signal import fftconvolve, convolve2d
from matplotlib import pyplot as plt

# Mittelwert über den Bildrand (z. B. äußere 20 Pixel eines 80x80-Bildes)
def border_mask(shape, width=20, side="all"):
    """Boolesche Maske für den Rand eines Bildes.

    side="all":  gesamter Rahmen der Breite `width` (bei 80x80 und width=20
                 sind das 4800 von 6400 Pixeln; innen bleiben 40x40 frei).
    side="top" | "bottom" | "left" | "right": nur ein Streifen
                 (Zeile 0 = "top"; Ecken gehören zu beiden angrenzenden Seiten).
    """
    ny, nx = shape
    if not 0 < width <= min(ny, nx):
        raise ValueError("width muss zwischen 1 und der kleineren Bildkante liegen")
    if side not in ("all", "top", "bottom", "left", "right"):
        raise ValueError("side ungültig")
    mask = np.zeros(shape, dtype=bool)
    if side in ("all", "top"):
        mask[:width, :] = True
    if side in ("all", "bottom"):
        mask[ny - width:, :] = True
    if side in ("all", "left"):
        mask[:, :width] = True
    if side in ("all", "right"):
        mask[:, nx - width:] = True
    return mask

def estimate_background_noise(data, mask, mode="std"):
    """Allgemeiner Untergrundrauschwert aus dem Randbereich `mask`.

    mode="std":    Standardabweichung der Randpixel (ddof=1).
    mode="excess": nur die Streuung über das Poisson-Rauschen hinaus,
                   sqrt(max(Var - Mittelwert, 0)). Sinnvoll, wenn der Rand
                   selbst Poisson-Counts enthält und nicht doppelt gezählt
                   werden soll (der Poisson-Anteil kommt ja schon über
                   sqrt(Bincount) dazu).
    """
    b = np.asarray(data, dtype=float)[mask]
    if b.size < 2:
        raise ValueError("Randbereich enthält zu wenige Pixel")
    if mode == "std":
        return float(b.std(ddof=1))
    if mode == "excess":
        return float(np.sqrt(max(b.var(ddof=1) - b.mean(), 0.0)))
    raise ValueError("bg_mode muss 'std' oder 'excess' sein")


def pixel_sigma(data, sigma_bg, combine="sum"):
    """Fehler pro Bin aus Untergrundrauschen und Poisson-Anteil sqrt(Bincount).

    combine="sum":        sigma_i = sigma_bg + sqrt(d_i)
    combine="quadrature": sigma_i = sqrt(sigma_bg^2 + d_i)   (übliche Addition
                          unabhängiger Fehler; zum Vergleich)
    """
    poisson = np.sqrt(np.clip(np.asarray(data, dtype=float), 0, None))
    if combine == "sum":
        return sigma_bg + poisson
    if combine == "quadrature":
        return np.sqrt(sigma_bg**2 + poisson**2)
    raise ValueError("combine muss 'sum' oder 'quadrature' sein")

def input_variance(data, psf, x_hat, mode="model"):
    """Poisson-Varianz der Eingangsdaten pro Pixel.

    mode="data":  Var = d  (Standard bei Poisson, aber bei 0 Counts exakt 0
                  -> unterschätzt die Unsicherheit in leeren Bins!)
    mode="model": Var = (A x_hat)_i, also die erwartete Zählrate laut Modell.
                  Leere Bins bekommen eine kleine, aber positive Varianz.
                  Das ist bei vielen Nullen die bessere Wahl.
    """
    if mode == "data":
        return data.astype(float)
    psf = psf / psf.sum()
    return np.clip(fftconvolve(x_hat, psf, mode="same"), 0, None)

def rl_uncertainty_mc(data, psf, n_iter=30, n_mc=500, seed=42,
                      border_width=20, mask=None, sigma_bg=None,
                      bg_mode="std", 
                    #   combine="quadrature"): 
                      combine="sum"):
    """Monte-Carlo-Fehlerfortpflanzung durch RL mit Untergrund + Poisson-Fehler.

    1. Untergrundrauschwert sigma_bg aus dem Randbereich (äußere `border_width`
       Pixel jeder Seite, oder eine eigene Maske `mask`) der Daten.
       Alternativ kann sigma_bg direkt vorgegeben werden.
    2. Fehler pro Bin: sigma_i = sigma_bg + sqrt(d_i)  (combine="sum").
       Leere Bins haben damit sigma_i = sigma_bg > 0.
    3. n_mc Realisationen: d_i + sigma_i * N(0, 1), bei 0 abgeschnitten
       (RL braucht nichtnegative Daten; das Abschneiden verschiebt den
       Mittelwert in dünn besetzten Bins leicht nach oben).
    4. Jede Realisation wird mit RL entfaltet.

    Rückgabe: (Mittelwert, Standardabweichung, samples)  wie bisher.
    sigma_bg und die Pixelfehler lassen sich mit estimate_background_noise
    und pixel_sigma getrennt abfragen.
    """
    rng = np.random.default_rng(seed)
    d = np.asarray(data, dtype=float)
    if mask is None:
        mask = border_mask(d.shape, border_width, "all")
    if sigma_bg is None:
        sigma_bg = estimate_background_noise(d, mask, bg_mode)
    sigma = pixel_sigma(d, sigma_bg, combine)

    samples = np.empty((n_mc,) + d.shape)
    for i in range(n_mc):
        noisy = np.clip(d + sigma * rng.standard_normal(d.shape), 0, None)
        samples[i] = restoration.richardson_lucy(noisy, psf, n_iter, clip=False)
    return samples.mean(axis=0), samples.std(axis=0, ddof=1), samples



# A.I. generated Richardson-Lucy Deconvolution with uncertainty propagation
# def rl_with_uncertainty(image, psf, iterations=20, n_mc=300, read_noise_std=0.0, seed=42, variance="model"):
    
#     rng = np.random.default_rng(seed)
#     x_hat = restoration.richardson_lucy(image.astype(float), psf, iterations, clip=False)
#     lam = input_variance(image, psf, x_hat, variance)
#     samples = np.empty((n_mc,) + image.shape)
#     for i in range(n_mc):
#         samples[i] = restoration.richardson_lucy(rng.poisson(lam).astype(float), psf, iterations, clip=False)
#     return samples.mean(axis=0), samples.std(axis=0, ddof=1)

# Richardson-Lucy Deconvolution algorithm from skimage package
def deconv_rl(measured, scint, iterations):
    return restoration.richardson_lucy(measured, scint, num_iter=iterations, clip=False)

# Re-convolve Deconvolution, compare with measured data and calculate sum of residuals
def residuals(measured, deconv_res, scint):
    reconv = np.array(conv2(deconv_res, scint, mode="same"))
    reconv_norm = np.sum(measured) / np.sum(reconv)
    reconv = reconv_norm * reconv
    return np.sum(np.abs(measured - reconv) ** 2)

# iterate with Richardson-Lucy algorithm until the sum of residuals between iteration steps deviate less then a cutoff value
def smart_deconv(measured, scint, iterations, close_to_zero=0.000001):
    iter_residuals = [residuals(measured, deconv_rl(measured, scint, n), scint) for n in range(iterations)]
    delta = np.abs(np.gradient(iter_residuals))
    delta *= 1 / max(delta)
    min_deviation = iterations
    for i in range(len(delta)):
        if delta[i] < close_to_zero:
            min_deviation = i
            break

    print(f"sensible cutoff was found to be {min_deviation} iterations")
    # plt.plot(iter_residuals)
    # plt.plot(np.abs(delta))
    # plt.show()
    # return deconv_rl(measured, scint, min_deviation), "smart deconv was used"
    # return rl_with_uncertainty(measured, scint, iterations=min_deviation, n_mc=200), "smart deconv was used"
    # return rl_with_uncertainty(measured, scint, iterations=25, n_mc=200), "smart deconv was used"
    return rl_uncertainty_mc(measured, scint, n_iter=min_deviation, n_mc=200), "smart deconv was used"
