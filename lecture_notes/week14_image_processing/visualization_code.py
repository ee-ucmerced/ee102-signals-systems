from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, display
FIGURES = Path('figures')

def show_figure(fig, filename):
    # Use the same plotted pixels in the notebook and in the LaTeX handout.
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / filename
    fig.savefig(path, dpi=180, facecolor='white')
    display(Image(filename=str(path)))
    plt.close(fig)

def signed_bins(length, shifted=False):
    bins = np.arange(length)
    signed = (bins + length // 2) % length - length // 2
    return np.fft.fftshift(signed) if shifted else signed

def draw_strip(ax, values, ticks):
    ax.imshow(values[np.newaxis, :], cmap='gray', interpolation='nearest',
              vmin=0, vmax=1, aspect='auto', origin='upper')
    ax.set_xticks(np.arange(len(ticks)), labels=ticks)
    ax.set_yticks([])
    ax.tick_params(axis='x', length=2, pad=1, labelsize=8)

def draw_image(ax, values, x_ticks, y_ticks, limits, stride):
    ax.imshow(values, cmap='gray', interpolation='nearest', origin='upper',
              vmin=limits[0], vmax=limits[1], aspect='equal')
    cols = np.arange(0, len(x_ticks), stride)
    rows = np.arange(0, len(y_ticks), stride)
    ax.set_xticks(cols, labels=x_ticks[cols])
    ax.set_yticks(rows, labels=y_ticks[rows])
    ax.tick_params(length=2, pad=1, labelsize=8)

def panel(ax, case, view):
    pixels, spectrum = case['pixels'], case['dft']
    if pixels.ndim == 1:
        if view == 'input':
            draw_strip(ax, pixels, np.arange(pixels.size))
        elif view == 'unshifted':
            draw_strip(ax, np.abs(spectrum) / pixels.size, np.arange(pixels.size))
        else:
            draw_strip(ax, np.fft.fftshift(np.abs(spectrum)) / pixels.size,
                       signed_bins(pixels.size, shifted=True))
        return

    rows, cols = pixels.shape
    if view == 'input':
        draw_image(ax, pixels, np.arange(cols), np.arange(rows),
                   case['input_limits'], case['stride'])
        return

    shifted = view == 'shifted'
    values = np.abs(spectrum)
    if case['log']:
        values = np.log1p(values)
        limits = (0, values.max())
    else:
        values = values / pixels.size
        limits = (0, 1)
    if shifted:
        values = np.fft.fftshift(values)
    x_ticks = signed_bins(cols, shifted=True) if shifted else np.arange(cols)
    y_ticks = signed_bins(rows, shifted=True) if shifted else np.arange(rows)
    draw_image(ax, values, x_ticks, y_ticks, limits, case['stride'])

def show_case(case, view):
    is_strip = case['pixels'].ndim == 1
    height = 1.45 if is_strip else 3.05
    fig, axes = plt.subplots(1, 2, figsize=(7.2, height), layout='constrained')
    panel(axes[0], case, 'input')
    panel(axes[1], case, view)
    axes[0].set_title(case['title'] + ' · input', fontsize=10)
    axes[1].set_title(view.capitalize() + ' magnitude', fontsize=10)
    if is_strip:
        axes[0].set_xlabel('Pixel position n', fontsize=9)
        axes[1].set_xlabel('Signed bin' if view == 'shifted' else 'DFT index k',
                           fontsize=9)
    else:
        axes[0].set(xlabel='Column index', ylabel='Row index')
        prefix = 'Signed ' if view == 'shifted' else ''
        axes[1].set(xlabel=prefix + 'column bin', ylabel=prefix + 'row bin')
    show_figure(fig, case['slug'] + '_' + view + '.png')

def dft_weights(length):
    bins = np.arange(length)
    return np.exp(-2j * np.pi * np.outer(bins, bins) / length)

def print_strip_dft(pixels, spectrum):
    # Clean floating point roundoff in the printed coefficients.
    rounded = np.round(spectrum, 6)
    rounded = np.where(np.abs(rounded) < 1e-10, 0, rounded)
    print('Input intensities:  ', pixels)
    print('Complex DFT:        ', rounded)
    print('Raw magnitudes:     ', np.round(np.abs(spectrum), 6))
    print('Grayscale levels:   ', np.round(np.abs(spectrum) / pixels.size, 6))
