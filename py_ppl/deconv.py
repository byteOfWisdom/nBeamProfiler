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

def plot_pixel_distribution(samples, pixel, x_hat=None, bins="auto",
                            percentiles=(16, 84), ax=None, show=True):
    """Histogramm der Werte eines einzelnen Pixels über alle MC-Realisationen.

    samples : Array n_mc x ny x nx (dritter Rückgabewert von rl_uncertainty_mc).
    pixel   : (zeile, spalte), also (iy, ix) wie bei der Array-Indizierung.
    x_hat   : optional, RL-Ergebnis auf den Originaldaten (info["x_hat"]);
              wird als gestrichelte Linie eingezeichnet.
    bins    : Anzahl oder Verfahren der Klassen (numpy/matplotlib, z. B. "auto").
    percentiles: untere/obere Grenze des schattierten Bereichs (16/84 % entspricht
              bei Normalverteilung etwa +-1 sigma).
    ax      : vorhandene matplotlib-Achse; sonst wird eine neue Figur erstellt.
    show    : plt.show() aufrufen (nur wenn ax nicht übergeben wurde).

    Rückgabe: (ax, stats) mit stats = dict(mean, std, median, lo, hi, x_hat).
    """

    samples = np.asarray(samples)
    if samples.ndim != 3:
        raise ValueError("samples muss die Form (n_mc, ny, nx) haben")
    iy, ix = pixel
    if not (-samples.shape[1] <= iy < samples.shape[1]
            and -samples.shape[2] <= ix < samples.shape[2]):
        raise IndexError(f"pixel {pixel} liegt außerhalb des Bildes {samples.shape[1:]}")
    vals = samples[:, iy, ix]
    lo, hi = np.percentile(vals, percentiles)
    stats = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)),
             "median": float(np.median(vals)), "lo": float(lo), "hi": float(hi),
             "x_hat": None if x_hat is None else float(np.asarray(x_hat)[iy, ix])}

    own_fig = ax is None
    if own_fig:
        _, ax = plt.subplots(figsize=(6, 4))
    ax.hist(vals, bins=bins, color="tab:blue", alpha=0.6)
    ax.axvspan(lo, hi, color="tab:orange", alpha=0.2,
               label=f"{percentiles[0]}-{percentiles[1]} %: [{lo:.3g}, {hi:.3g}]")
    ax.axvline(stats["mean"], color="tab:orange", label=f"Mittelwert {stats['mean']:.3g}")
    if x_hat is not None:
        ax.axvline(stats["x_hat"], color="tab:red", ls="--",
                   label=f"RL (Originaldaten) {stats['x_hat']:.3g}")
    ax.set_xlabel(f"Wert von Pixel (zeile={iy}, spalte={ix})")
    ax.set_ylabel("Anzahl Realisationen")
    ax.set_title(f"MC-Verteilung, sigma = {stats['std']:.3g}  (n = {vals.size})")
    ax.legend(fontsize=8)
    if own_fig:
        ax.figure.tight_layout()
        if show:
            plt.show()
    return ax, stats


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


# Richardson-Lucy Deconvolution algorithm from skimage package
def deconv_rl(measured, scint, iterations):
    return restoration.richardson_lucy(measured, scint, num_iter=iterations, clip=False)


# Re-convolve Deconvolution, compare with measured data and calculate sum of residuals
def residuals(measured, deconv_res, scint):
    reconv = np.array(conv2(deconv_res, scint, mode="same"))    # re-convolve deconvolved image with the same PSF
    reconv_norm = np.sum(measured) / np.sum(reconv)             # calculate normalization factor
    reconv = reconv_norm * reconv                               # normalize re-convolved data
    return np.sum(np.abs(measured - reconv) ** 2)               # sum of squared residuals. minimized by ordinary least squares
    # return np.sum(measured - reconv)                          # sum of residuals. should be around 0 in ordinary least squares


# iterate with Richardson-Lucy algorithm until the sum of residuals between iteration steps deviate less then a cutoff value
def smart_deconv(measured, scint, iterations):

    iter_residuals = [residuals(measured, deconv_rl(measured, scint, n), scint) for n in range(iterations)]
    delta = np.abs(np.gradient(iter_residuals))
    # delta = np.gradient(iter_residuals)
    delta *= 1 / max(delta)
    min_deviation = iterations
    min_peaks_residuals, _ = find_peaks(-np.array(iter_residuals))
    min_peaks_delta, _ = find_peaks(-delta)
    

    plt.plot(iter_residuals)
    # plt.plot(delta)
    plt.xlim(left=3)
    # plt.yscale('log')
    plt.show()

    print('The minimum of SSRs is at: ' + str(min_peaks_residuals))
    print('The minimum of Gradients is at: ' + str(min_peaks_delta))
    min_deviation = min_peaks_delta[-1]
    print(f"sensible cutoff was found to be {min_deviation} iterations")

    result = deconv_rl(measured, scint, iterations=min_deviation)
    mean_mc, std_mc, samples = rl_uncertainty_mc(measured, scint, n_iter=min_deviation, n_mc=1500, border_width=20)

    # ---- Verteilung einzelner Pixel über alle MC-Realisationen ----
    fig2, axs = plt.subplots(1, 2, figsize=(12, 4))
    _, st_peak = plot_pixel_distribution(samples, (40, 33), ax=axs[0])
    _, st_rand = plot_pixel_distribution(samples, (10, 10), ax=axs[1])
    print(f"Pixel (40, 33) Peak : {st_peak['mean']:.2f} +- {st_peak['std']:.2f}")
    print(f"Pixel (10, 10) Rand : {st_rand['mean']:.3f} +- {st_rand['std']:.3f}")
    plt.tight_layout()
    plt.show()
    

    return result, std_mc, "smart deconv was used"
    # return rl_uncertainty_mc(measured, scint, n_iter=38, n_mc=200), "fixed number of iterations was used"



