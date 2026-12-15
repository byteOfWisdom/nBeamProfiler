import numpy as np


def only_scint(bin_count, size, area_size=30., gaussian_amp=0.25): # cubic scintillator is 2.54cm wide, scanning length of stages is 30cm
    scint_ratio = size / area_size          # 2.54cm/30cm = 0.85 -> size of scint / scanning length
    bins = bin_count * scint_ratio          # 80 lines * 0.85 = 6.77 -> number of lines the scintillator takes
    one_bins = int(np.floor(bins))          # 6.77 floored to 6
    partial_bins = 0.5 * (bins - one_bins)  # 0.5 * (6.77 - 6) = 0.385 -> the size of the scintillator cannot be 
                                            # expressed as a multiple of the linewidth, there is a rest of a bin. 
                                            # It is (6.77-6)=0.77 bins too wide.
                                            # Too compensate for this, half of that value will be added to the efficiency mask. 

    mat = np.zeros((one_bins + 2, one_bins + 2))     # create (6+2 x 6+2) matrix filled with zeros
    for i in range(0, one_bins + 2):                 # make every entry equal to partial_bins = 0.385
        mat[i][0:one_bins + 2] += partial_bins
    for i in range(1, one_bins + 1):                 # make every entry equal to 1, except the border of the matrix
        mat[i][1:one_bins + 1] += 1.0 - partial_bins # this is to compensate for the rest bin

    x, y = np.meshgrid(np.linspace(-1, 1, one_bins + 2), np.linspace(-1, 1, one_bins + 2))  # create coordinates for the 2D gaussian
    efficiency_mask = np.exp(- (x**2 + y**2) / 0.5)                                         # 2D gaussian, sigma = 1
    efficiency_mask *= 1 / np.max(efficiency_mask)                                          # normalize 2D gaussian
    efficiency_mask *= gaussian_amp                                                         # re-introduce an amplitude 

    # mat = mat * efficiency_mask
    mat += efficiency_mask  # added 2D gaussian to matrix
    mat *= 1 / np.max(mat)  # normalized matrix
    mat *= 1 / np.sum(mat)  # normalized matrix
    return mat


def square_scint(bin_count, size, area_size=30., gaussian_amp=0.25):

    os = only_scint(bin_count, size, area_size, gaussian_amp)
    return os

    mat = np.zeros((bin_count, bin_count))
    x, y = np.shape(os)

    for i in range(x):
        for j in range(y):
            mat[i][j] = os[i][j]

    xs, ys, amps = [], [], []
    for i in range(bin_count):
        for j in range(bin_count):
            xs.append(i)
            ys.append(j)
            amps.append(mat[i][j])

    # csv_print(xs, ys, amps)
    return xs, ys, amps
