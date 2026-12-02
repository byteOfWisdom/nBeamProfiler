from skimage import restoration
import numpy as np
from scipy.signal import convolve2d as conv2
from scipy.signal import fftconvolve, convolve2d, find_peaks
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

def _sk_rl(d, psf, num_iter): #Just a wrapper for RL-algo from skimage
    """skimage-RL nach genau num_iter Iterationen (clip=False für Zähldaten)."""
    return restoration.richardson_lucy(d, psf, num_iter=num_iter, clip=False)

def richardson_lucy(data, psf, n_iter=100, stop=None, sigma=None, chi2_target=1.0, min_iter=1, return_info=False):
    """RL-Entfaltung mit skimage.restoration.richardson_lucy.

    n_iter     : feste Iterationszahl (stop=None) bzw. Obergrenze (>= 1).
    stop       : None | "chi2" (siehe Modul-Docstring).
    sigma      : Fehler pro Bin (Array oder Zahl) für das reduzierte Chi-Quadrat.
                 Ohne Angabe: sqrt(max(d, 1)).
    chi2_target: Schwelle für stop="chi2".
    min_iter   : das Kriterium wird frühestens nach so vielen Iterationen
                 angewendet.
    return_info: gibt zusätzlich ein dict zurück: n_iter (tatsächlich benutzt),
                 reason ("chi2" | "n_iter") und chi2 (Verlauf; Eintrag k gehört
                 zur Iterationszahl k+1; bei stop=None nur der Endwert).
    """
    if stop not in (None, "chi2"):
        raise ValueError("stop muss None oder 'chi2' sein")
    if n_iter < 1:
        raise ValueError("n_iter muss >= 1 sein")
    psf = np.asarray(psf, dtype=float)
    psf = psf / psf.sum()
    d = np.asarray(data, dtype=float)

    sig = (np.sqrt(np.maximum(d, 1.0)) if sigma is None
           else np.broadcast_to(np.asarray(sigma, dtype=float), d.shape))
    sig = np.maximum(sig, 1e-12)

    def chi2_of(x):
        model = fftconvolve(x, psf, mode="same")
        return float(np.sum(((d - model) / sig) ** 2) / d.size)

    if stop is None:
        x = _sk_rl(d, psf, n_iter)
        if return_info:
            return x, {"n_iter": n_iter, "reason": "n_iter",
                       "chi2": np.array([chi2_of(x)])}
        return x

    chi_hist = []
    reason = "n_iter"
    k_used = n_iter
    x = None
    for k in range(1, n_iter + 1):
        x = _sk_rl(d, psf, k)
        chi2 = chi2_of(x)
        chi_hist.append(chi2)
        if k >= min_iter and chi2 <= chi2_target:
            reason, k_used = "chi2", k
            break

    if return_info:
        return x, {"n_iter": k_used, "reason": reason, "chi2": np.array(chi_hist)}
    return x

def rl_uncertainty_mc_with_chi2(data, psf, n_iter=100, n_mc=500, seed=42,
                      border_width=20, mask=None, sigma_bg=None,
                      bg_mode="std", combine="quadrature",
                      stop="chi2", chi2_target=1.0,
                      per_sample_stop=False):
    """Monte-Carlo-Fehlerfortpflanzung durch RL mit Untergrund + Poisson-Fehler.

    1. sigma_bg aus dem Randbereich (äußere `border_width` Pixel jeder Seite
       oder eigene `mask`) der Daten; alternativ direkt über `sigma_bg=`.
    2. Fehler pro Bin: sigma_i = sigma_bg + sqrt(d_i)  (combine="sum").
    3. Iterationszahl: RL mit Abbruchkriterium `stop` auf den Originaldaten.
       per_sample_stop=False (Standard): diese Iterationszahl wird für alle
         Realisationen übernommen (Fehler bei fester Iterationszahl).
       per_sample_stop=True: das Kriterium wird für jede Realisation einzeln
         angewendet (deutlich langsamer, siehe Modul-Docstring).
    4. n_mc Realisationen: d_i + sigma_i * N(0, 1), bei 0 abgeschnitten
       (RL braucht nichtnegative Daten; das Abschneiden verschiebt den
       Mittelwert in dünn besetzten Bins nach oben, bei sehr großem sigma_bg
       und vielen Nullbins deutlich).

    Rückgabe: (Mittelwert, Standardabweichung, samples, info)
      info: dict mit x_hat (RL auf Originaldaten), n_iter (int bzw. Array bei
            per_sample_stop), stop_reason, chi2, sigma_bg, sigma.
    """
    rng = np.random.default_rng(seed)
    d = np.asarray(data, dtype=float)
    if mask is None:
        mask = border_mask(d.shape, border_width, "all")
    if sigma_bg is None:
        sigma_bg = estimate_background_noise(d, mask, bg_mode)
    sigma = pixel_sigma(d, sigma_bg, combine)

    x_hat, info0 = richardson_lucy(d, psf, n_iter, stop=stop, sigma=sigma,
                                   chi2_target=chi2_target, return_info=True)
    n_fix = info0["n_iter"]

    samples = np.empty((n_mc,) + d.shape)
    used = np.full(n_mc, n_fix)
    for i in range(n_mc):
        noisy = np.clip(d + sigma * rng.standard_normal(d.shape), 0, None)
        if per_sample_stop:
            samples[i], inf = richardson_lucy(noisy, psf, n_iter, stop=stop,
                                              sigma=sigma, chi2_target=chi2_target,
                                              return_info=True)
            used[i] = inf["n_iter"]
        else:
            samples[i] = richardson_lucy(noisy, psf, n_fix)

    info = {"x_hat": x_hat,
            "n_iter": used if per_sample_stop else n_fix,
            "stop_reason": info0["reason"],
            "chi2": info0["chi2"],
            "sigma_bg": sigma_bg, "sigma": sigma}
    print(str(n_fix) + " iterations used")
    return samples.mean(axis=0), samples.std(axis=0, ddof=1), samples, info

def rl_uncertainty_mc(data, psf, n_iter=30, n_mc=500, seed=42,
                      border_width=20, mask=None, sigma_bg=None,
                      bg_mode="std", 
                      combine="quadrature"): 
                    #   combine="sum"):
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

# def input_variance(data, psf, x_hat, mode="model"):
#     """Poisson-Varianz der Eingangsdaten pro Pixel.

#     mode="data":  Var = d  (Standard bei Poisson, aber bei 0 Counts exakt 0
#                   -> unterschätzt die Unsicherheit in leeren Bins!)
#     mode="model": Var = (A x_hat)_i, also die erwartete Zählrate laut Modell.
#                   Leere Bins bekommen eine kleine, aber positive Varianz.
#                   Das ist bei vielen Nullen die bessere Wahl.
#     """
#     if mode == "data":
#         return data.astype(float)
#     psf = psf / psf.sum()
#     return np.clip(fftconvolve(x_hat, psf, mode="same"), 0, None)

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

def change_in_RL(measured, scint, iterations, tol=0.0015):
    
    if iterations >= 0:
        # change between iterations
        data_prev   = deconv_rl(measured, scint, iterations-1)
        data        = deconv_rl(measured, scint, iterations)
        data_next   = deconv_rl(measured, scint, iterations+1)
        # change      = np.linalg.norm(data - data_prev) / max(np.linalg.norm(data_prev), 1e-12)
        # print("Iteration: " + str(iterations) + " Change: " + str(change))

        # change towards original data and re-convolved
        # convolved   = np.array(conv2(data, scint, mode="same"))
        convolved   = np.array(conv2(data_next, scint, mode="same"))
        change_orig = np.linalg.norm(convolved - measured) / max(np.linalg.norm(measured), 1e-12)
        # print("Iteration: " + str(iterations) + " Change: " + str(change_orig))
        return change_orig


# Re-convolve Deconvolution, compare with measured data and calculate sum of residuals
def residuals(measured, deconv_res, scint):
    reconv = np.array(conv2(deconv_res, scint, mode="same"))    # re-convolve deconvolved image with the same PSF
    reconv_norm = np.sum(measured) / np.sum(reconv)             # calculate normalization factor
    reconv = reconv_norm * reconv                               # normalize re-convolved data
    return np.sum(np.abs(measured - reconv) ** 2)               # sum of squared residuals. minimized by ordinary least squares
    # return np.sum(measured - reconv)                          # sum of residuals. should be around 0 in ordinary least squares

# iterate with Richardson-Lucy algorithm until the sum of residuals between iteration steps deviate less then a cutoff value
def smart_deconv(measured, scint, iterations, close_to_zero=0.000001):

    # for n in range(iterations+1):
    #     change_in_RL(measured, scint, n)

    # change_in_orig = [change_in_RL(measured, scint, n) for n in range(iterations+1)]
    # print(change_in_orig)
    # norm_change_in_orig = np.abs(np.gradient(change_in_orig)) / max(np.abs(np.gradient(change_in_orig)))
    # print(norm_change_in_orig)

    # for i in range(len(norm_change_in_orig)):
    #     if norm_change_in_orig[i] < 0.00001:
    #         min_deviation_2 = i
    #         break

    iter_residuals = [residuals(measured, deconv_rl(measured, scint, n), scint) for n in range(iterations)]
    # print(np.array(iter_residuals))
    delta = np.abs(np.gradient(iter_residuals))
    delta *= 1 / max(delta)
    min_deviation = iterations
    # print(delta)
    min_peaks, _ = find_peaks(-delta)
    print(min_peaks)
    min_deviation = min_peaks[-1]

    # for i in range(len(delta)):
    #     # if delta[i] < close_to_zero:
    #     # print(i)
    #     # print(len(delta)-1)
    #     if i < len(delta-2)-1:
    #         if delta[i+1] > delta[i]:
    #             min_deviation = i
    #             # break

    # print(f"sensible cutoff was found to be {min_deviation_2} iterations")
    print(f"sensible cutoff was found to be {min_deviation} iterations")
    # plt.plot(iter_residuals)
    plt.plot(np.abs(delta))
    plt.yscale('log')
    plt.show()
    # return deconv_rl(measured, scint, min_deviation), "smart deconv was used"
    # return rl_uncertainty_mc(measured, scint, n_iter=min_deviation, n_mc=200), "smart deconv was used"
    return rl_uncertainty_mc(measured, scint, n_iter=38, n_mc=200), "fixed number of iterations was used"



