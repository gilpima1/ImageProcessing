import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from PIL import ImageFilter



def q1_a():
    C = 1
    GAMMA = [0.04, 0.1, 0.2, 0.4, 0.67, 1, 1.5, 2.5, 5, 10, 25]

    transformation = 1/255
    reverse_transformation = 255

    r = np.arange(256)
    r_transformed = r * transformation

    plt.figure(figsize=(9,6))
    for i in range(len(GAMMA)):
        s_transformed = C * r_transformed**GAMMA[i]
        s = s_transformed * reverse_transformation
        plt.plot(r, s, label=f"$\\gamma = {GAMMA[i]}$")

    plt.xlabel('r')
    plt.ylabel('s(r)')
    plt.title("Power-Law Transformation ($s = c \\cdot r^\\gamma$, $c = 1$)")
    plt.xlim(0,255)
    plt.ylim(0,255)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

def q1_b():
    img = np.array(Image.open("mri_spine.jpg").convert("L"))

    GAMMA = 0.4
    C = 1

    transformation = 1 / 255
    reverse_transformation = 255

    r = np.arange(256)
    r_transformed = r * transformation

    LUT = np.zeros(256)
    for i in range(256):
        s_transformed = C * r_transformed[i] ** GAMMA
        LUT[i] = s_transformed * reverse_transformation

    LUT = np.clip(LUT, 0, 255)

    height, width = img.shape
    out_img = np.zeros((height, width))
    for i in range(height):
        for j in range(width):
            out_img[i, j] = LUT[img[i, j]]

    out_img = np.round(out_img)

    img_hist = np.zeros(256)
    out_img_hist = np.zeros(256)
    for i in range(height):
        for j in range(width):
            img_hist[img[i, j]] += 1
            out_img_hist[int(out_img[i, j])] += 1

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    axes[0, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Original Image")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(out_img, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title(f"Output Image ($\\gamma={GAMMA}, c={C}$)")
    axes[0, 1].axis("off")

    axes[1, 0].bar(r, img_hist, width=1)
    axes[1, 0].set_title("Original Histogram")

    axes[1, 1].bar(r, out_img_hist, width=1)
    axes[1, 1].set_title("Output Histogram")

    axes[1, 0].set_xlim(-5, 260)
    axes[1, 1].set_xlim(-5, 260)

    plt.tight_layout()
    plt.show()

def q1_c():
    img = np.array(Image.open("mri_spine.jpg").convert("L"))

    height, width = img.shape
    img_hist = np.zeros(256)
    for i in range(height):
        for j in range(width):
            img_hist[img[i, j]] += 1

    counter = 0
    img_pixel_probabilty = np.zeros(256)
    for i in range(len(img_hist)):
        counter += img_hist[i]
        img_pixel_probabilty[i] = counter
    img_pixel_probabilty = img_pixel_probabilty / counter

    LUT = np.round(img_pixel_probabilty * 255)

    out_img = np.zeros((height, width))
    for i in range(height):
        for j in range(width):
            out_img[i, j] = LUT[img[i, j]]

    out_img_hist = np.zeros(256)
    for i in range(height):
        for j in range(width):
            out_img_hist[int(out_img[i, j])] += 1

    r = np.arange(256)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(r, LUT)
    axes[0].set_title("LUT")
    axes[0].set_xlabel("r")
    axes[0].set_ylabel("s(r)")
    axes[0].set_xlim(0, 255)
    axes[0].set_ylim(0, 255)
    axes[0].grid(True, alpha=0.3)

    axes[1].imshow(out_img, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Equalized Image")
    axes[1].axis("off")

    axes[2].bar(r, out_img_hist, width=1)
    axes[2].set_title("Equalized Histogram")
    axes[2].set_xlim(-5, 260)

    plt.tight_layout()
    plt.show()

def q1_d(img=None, T=5, show_plot=True):
  if img is None:
    img = np.array(Image.open("mri_spine.jpg").convert("L"))

  height, width = img.shape
  img_hist = np.zeros(256)
  for i in range(height):
    for j in range(width):
      img_hist[img[i, j]] += 1

  counter = 0
  img_pixel_probabilty = np.zeros(256)
  for i in range(T + 1, len(img_hist)):
    counter += img_hist[i]
    img_pixel_probabilty[i] = counter
  if counter > 0:
    img_pixel_probabilty = img_pixel_probabilty / counter

  LUT = np.round(img_pixel_probabilty * 255)
  LUT[: T + 1] = np.arange(T + 1)

  out_img = np.zeros((height, width))
  for i in range(height):
    for j in range(width):
      out_img[i, j] = LUT[img[i, j]]

  if show_plot:
    out_img_hist = np.zeros(256)
    for i in range(height):
      for j in range(width):
        out_img_hist[int(out_img[i, j])] += 1

    r = np.arange(256)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(r, LUT)
    axes[0].set_title("LUT")
    axes[0].set_xlabel("r")
    axes[0].set_ylabel("s(r)")
    axes[0].set_xlim(0, 255)
    axes[0].set_ylim(0, 255)
    axes[0].grid(True, alpha=0.3)

    axes[1].imshow(out_img, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(f"Thresholded Equalized Image (T={T})")
    axes[1].axis("off")

    axes[2].bar(r, out_img_hist, width=1)
    axes[2].set_title("Equalized Histogram")
    axes[2].set_xlim(-5, 260)

    plt.tight_layout()
    plt.show()

  return out_img, img_hist

def q1_e():
  img = np.array(Image.open("mri_spine.jpg").convert("L"))
  height, width = img.shape

  rows = [0, int(0.33 * height), int(0.66 * height), height]
  cols = [0, int(0.35 * width), int(0.78 * width), width]

  T_vals = [[10, 6, 8], [10, 5, 8], [10, 5, 8]]

  out_img = np.zeros((height, width))
  r = np.arange(256)
  fig, axes = plt.subplots(3, 3, figsize=(14, 10))

  for bi in range(3):
    for bj in range(3):
      block = img[rows[bi] : rows[bi + 1], cols[bj] : cols[bj + 1]]
      T = T_vals[bi][bj]
      out_block, hist = q1_d(block, T, show_plot=False)
      out_img[rows[bi] : rows[bi + 1], cols[bj] : cols[bj + 1]] = out_block

      axes[bi, bj].bar(r, hist, width=1)
      axes[bi, bj].set_title(f"Block ({bi+1},{bj+1}) - T={T}")
      axes[bi, bj].set_xlim(-5, 260)

  plt.tight_layout()
  plt.show()

  plt.figure(figsize=(6, 6))
  plt.imshow(out_img, cmap="gray", vmin=0, vmax=255)
  plt.title("Block-wise Thresholded Equalization")
  plt.axis("off")
  plt.show()

def q2_a():
  img = np.array(Image.open("Uma.jpg").convert("L"))

  F = np.fft.fft2(img)
  F_shift = np.fft.fftshift(F)
  magnitude_spectrum = np.abs(F_shift)

  fig, axes = plt.subplots(1, 3, figsize=(15, 4))

  axes[0].imshow(img, cmap="gray", vmin=0, vmax=255)
  axes[0].set_title("Original Image")
  axes[0].axis("off")

  axes[1].imshow(magnitude_spectrum, cmap="gray")
  axes[1].set_title("Fourier Magnitude Spectrum")
  axes[1].axis("off")

  axes[2].imshow(np.log(1 + magnitude_spectrum), cmap="gray")
  axes[2].set_title("Fourier Log Magnitude Spectrum")
  axes[2].axis("off")

  plt.tight_layout()
  plt.show()

def q2_b():
  img = np.array(Image.open("Uma.jpg").convert("L"))
  F_shifted = np.fft.fftshift(np.fft.fft2(img))

  rows, cols = F_shifted.shape
  center_r, center_c = rows // 2, cols // 2
  band_r = int(np.round(0.05 * rows))
  band_c = int(np.round(0.05 * cols))

  r_start = center_r - band_r // 2
  r_end = r_start + band_r
  c_start = center_c - band_c // 2
  c_end = c_start + band_c

  F_filtered = np.zeros_like(F_shifted, dtype=complex)
  F_filtered[r_start:r_end, :] = F_shifted[r_start:r_end, :]
  F_filtered[:, c_start:c_end] = F_shifted[:, c_start:c_end]

  img_reconstructed = np.abs(np.fft.ifft2(np.fft.ifftshift(F_filtered)))

  fig, axes = plt.subplots(1, 3, figsize=(16, 5))

  axes[0].imshow(np.abs(F_filtered), cmap="gray")
  axes[0].set_title("Filtered 2D FFT Magnitude (5% Low Freqs)")
  axes[0].set_xlabel("u")
  axes[0].set_ylabel("v")

  axes[1].imshow(np.log(1 + np.abs(F_filtered)), cmap="gray")
  axes[1].set_title("Filtered 2D FFT Log Magnitude")
  axes[1].set_xlabel("u")
  axes[1].set_ylabel("v")

  axes[2].imshow(img_reconstructed, cmap="gray", vmin=0, vmax=255)
  axes[2].set_title("Reconstructed Image (Inverse FFT)")
  axes[2].set_xlabel("X")
  axes[2].set_ylabel("Y")

  plt.tight_layout()
  plt.show()

def q2_c():
  img = np.array(Image.open("Uma.jpg").convert("L"))

  F = np.fft.fft2(img)
  F_shift = np.fft.fftshift(F)
  magnitude_spectrum = np.abs(F_shift)

  col_sums = np.sum(magnitude_spectrum, axis=0)
  num_cols = int(np.round(0.05 * len(col_sums)))
  dominant_cols = np.argsort(col_sums)[::-1][:num_cols]

  print(dominant_cols)
  return dominant_cols

def q2_d():
  img = np.array(Image.open("Uma.jpg").convert("L"))

  F = np.fft.fft2(img)
  F_shift = np.fft.fftshift(F)
  magnitude_spectrum = np.abs(F_shift)

  row_sums = np.sum(magnitude_spectrum, axis=1)
  num_rows = int(np.round(0.05 * len(row_sums)))
  dominant_rows = np.argsort(row_sums)[::-1][:num_rows]

  print(dominant_rows)
  return dominant_rows

def q2_e():
  img = np.array(Image.open("Uma.jpg").convert("L"))
  F_shifted = np.fft.fftshift(np.fft.fft2(img))
  magnitude_spectrum = np.abs(F_shifted)

  col_sums = np.sum(magnitude_spectrum, axis=0)
  num_cols = int(np.round(0.05 * len(col_sums)))
  dominant_cols = np.argsort(col_sums)[::-1][:num_cols]

  row_sums = np.sum(magnitude_spectrum, axis=1)
  num_rows = int(np.round(0.05 * len(row_sums)))
  dominant_rows = np.argsort(row_sums)[::-1][:num_rows]

  F_filtered = np.zeros_like(F_shifted, dtype=complex)
  F_filtered[dominant_rows, :] = F_shifted[dominant_rows, :]
  F_filtered[:, dominant_cols] = F_shifted[:, dominant_cols]

  img_reconstructed = np.abs(np.fft.ifft2(np.fft.ifftshift(F_filtered)))

  fig, axes = plt.subplots(1, 3, figsize=(16, 5))

  axes[0].imshow(np.abs(F_filtered), cmap="gray")
  axes[0].set_title("Filtered 2D FFT Magnitude (Dominant Rows & Cols)")
  axes[0].set_xlabel("u")
  axes[0].set_ylabel("v")

  axes[1].imshow(np.log(1 + np.abs(F_filtered)), cmap="gray")
  axes[1].set_title("Filtered 2D FFT Log Magnitude")
  axes[1].set_xlabel("u")
  axes[1].set_ylabel("v")

  axes[2].imshow(img_reconstructed, cmap="gray", vmin=0, vmax=255)
  axes[2].set_title("Reconstructed Image (Inverse FFT)")
  axes[2].set_xlabel("X")
  axes[2].set_ylabel("Y")

  plt.tight_layout()
  plt.show()

def q2_f():
  img = np.array(Image.open("Uma.jpg").convert("L"))
  F_shifted = np.fft.fftshift(np.fft.fft2(img))
  magnitude_spectrum = np.abs(F_shifted)

  num_keep = int(np.round(0.10 * magnitude_spectrum.size))
  flat_indices = np.argsort(magnitude_spectrum.ravel())[::-1][:num_keep]

  mask = np.zeros(magnitude_spectrum.size, dtype=bool)
  mask[flat_indices] = True
  mask = mask.reshape(magnitude_spectrum.shape)

  F_filtered = np.where(mask, F_shifted, 0)
  img_reconstructed = np.abs(np.fft.ifft2(np.fft.ifftshift(F_filtered)))

  fig, axes = plt.subplots(1, 3, figsize=(16, 5))

  axes[0].imshow(np.abs(F_filtered), cmap="gray")
  axes[0].set_title("Filtered 2D FFT Magnitude (Top 10% 2D Freqs)")
  axes[0].set_xlabel("u")
  axes[0].set_ylabel("v")

  axes[1].imshow(np.log(1 + np.abs(F_filtered)), cmap="gray")
  axes[1].set_title("Filtered 2D FFT Log Magnitude")
  axes[1].set_xlabel("u")
  axes[1].set_ylabel("v")

  axes[2].imshow(img_reconstructed, cmap="gray", vmin=0, vmax=255)
  axes[2].set_title("Reconstructed Image (Inverse FFT)")
  axes[2].set_xlabel("X")
  axes[2].set_ylabel("Y")

  plt.tight_layout()
  plt.show()

def erode(img, se):
  H, W = img.shape
  kh, kw = se.shape
  pad_h = kh // 2
  pad_w = kw // 2

  padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")
  out = np.zeros((H, W))

  for i in range(H):
    for j in range(W):
      window = padded[i : i + kh, j : j + kw]
      out[i, j] = np.min(window[se])

  return out
def dilate(img, se):
  H, W = img.shape
  kh, kw = se.shape
  pad_h = kh // 2
  pad_w = kw // 2

  padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")
  out = np.zeros((H, W))

  for i in range(H):
    for j in range(W):
      window = padded[i : i + kh, j : j + kw]
      out[i, j] = np.max(window[se])

  return out
def opening(img, se):
  return dilate(erode(img, se), se)
def closing(img, se):
  return erode(dilate(img, se), se)
def q5_a_a():
  img = np.array(Image.open("crazyBioComp.jpg").convert("L"),dtype=np.float64)

  square = np.ones((9, 9), dtype=bool)
  vertical_line = np.ones((15, 1), dtype=bool)
  horizontal_line = np.ones((1, 15), dtype=bool)

  elements = [square, vertical_line, horizontal_line]
  names = ["Square 9x9", "Vertical Line 15x1", "Horizontal Line 1x15"]

  fig, axes = plt.subplots(3, 3, figsize=(14, 12))
  i = 0

  for se in elements:
      opened = opening(img, se)
      closed = closing(img, se)
      top_hat = img - opened
      bottom_hat = closed - img

      axes[i, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
      axes[i, 0].set_title(f"Original ({names[i]})")
      axes[i, 0].axis("off")

      axes[i, 1].imshow(top_hat, cmap="gray")
      axes[i, 1].set_title(f"Top Hat ({names[i]})")
      axes[i, 1].axis("off")

      axes[i, 2].imshow(bottom_hat, cmap="gray")
      axes[i, 2].set_title(f"Bottom Hat ({names[i]})")
      axes[i, 2].axis("off")

      i += 1

  plt.tight_layout()
  plt.show()

def q5_a_b():
    img = np.array(Image.open("keyboard.jpg").convert("L"), dtype=np.float64)

    plt.figure(figsize=(8, 6))
    plt.imshow(img, cmap="gray", vmin=0, vmax=255)
    plt.title("Original Keyboard")
    plt.axis("off")
    plt.tight_layout()
    plt.show()

def q5_a_c():
    img = np.array(Image.open("keyboard.jpg").convert("L"), dtype=np.float64)

    vertical_line = np.ones((8, 1), dtype=bool)
    horizontal_line = np.ones((1, 8), dtype=bool)
    square = np.ones((8, 8), dtype=bool)

    eroded_vertical = erode(img, vertical_line)
    eroded_horizontal = erode(img, horizontal_line)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(eroded_vertical, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Erode - Vertical Line (8x1)")
    axes[0].axis("off")

    axes[1].imshow(eroded_horizontal, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Erode - Horizontal Line (1x8)")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()

def q5_a_d():
    img = np.array(Image.open("keyboard.jpg").convert("L"), dtype=np.float64) / 255

    vertical_line = np.ones((8, 1), dtype=bool)
    horizontal_line = np.ones((1, 8), dtype=bool)

    eroded_vertical = erode(img, vertical_line)
    eroded_horizontal = erode(img, horizontal_line)

    sum_img = eroded_vertical + eroded_horizontal
    binary_img = (sum_img > 0.2).astype(np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(sum_img, cmap="gray")
    axes[0].set_title("Sum Image (Vertical + Horizontal)")
    axes[0].axis("off")

    axes[1].imshow(binary_img, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Binary Image (Threshold = 0.2)")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()

def load_gray(path, dtype=np.float64):
    """Load an image file as a 2D grayscale array in [0, 255]."""
    return np.array(Image.open(path).convert("L"), dtype=dtype)


def fft_amplitude_phase(img):
    """Return the 2D FFT of img (unshifted) together with its amplitude and phase."""
    F = np.fft.fft2(img)
    return F, np.abs(F), np.angle(F)


def q3_a():
    anna = load_gray("Anna.jpg")
    cat = load_gray("cat.jpg")

    F_anna, amp_anna, phase_anna = fft_amplitude_phase(anna)
    F_cat, amp_cat, phase_cat = fft_amplitude_phase(cat)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    items = [("Anna", anna, amp_anna, phase_anna), ("Cat", cat, amp_cat, phase_cat)]

    for row, (name, img, amp, phase) in enumerate(items):
        axes[row, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[row, 0].set_title(f"{name} - Original")
        axes[row, 0].axis("off")

        # fftshift is applied to a copy for display only (DC term at the center);
        # the spectra themselves stay unshifted for later use.
        axes[row, 1].imshow(np.log(1 + np.fft.fftshift(amp)), cmap="gray")
        axes[row, 1].set_title(f"{name} - FFT Log Amplitude (fftshift)")
        axes[row, 1].set_xlabel("u")
        axes[row, 1].set_ylabel("v")

        axes[row, 2].imshow(np.fft.fftshift(phase), cmap="gray", vmin=-np.pi, vmax=np.pi)
        axes[row, 2].set_title(f"{name} - FFT Phase (fftshift)")
        axes[row, 2].set_xlabel("u")
        axes[row, 2].set_ylabel("v")

    plt.tight_layout()
    plt.show()

    return F_anna, F_cat


def image_from_amplitude_phase(amp, phase):
    """Build a spectrum from amplitude and phase and return its inverse 2D FFT.

    The result is real up to floating-point error, so the real part is taken.
    """
    F = amp * np.exp(1j * phase)
    return np.real(np.fft.ifft2(F))


def q3_b():
    anna = load_gray("Anna.jpg")
    cat = load_gray("cat.jpg")

    _, amp_anna, phase_anna = fft_amplitude_phase(anna)
    _, amp_cat, phase_cat = fft_amplitude_phase(cat)

    anna_amp_cat_phase = image_from_amplitude_phase(amp_anna, phase_cat)
    cat_amp_anna_phase = image_from_amplitude_phase(amp_cat, phase_anna)

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))

    axes[0, 0].imshow(anna, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Anna - Original")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cat, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("Cat - Original")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(anna_amp_cat_phase, cmap="gray")
    axes[1, 0].set_title("Anna Amplitude + Cat Phase")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(cat_amp_anna_phase, cmap="gray")
    axes[1, 1].set_title("Cat Amplitude + Anna Phase")
    axes[1, 1].axis("off")

    plt.tight_layout()
    plt.show()

    return anna_amp_cat_phase, cat_amp_anna_phase


def q3_c():
    anna = load_gray("Anna.jpg")
    _, amp_anna, phase_anna = fft_amplitude_phase(anna)

    rng = np.random.default_rng(0)
    # Amplitude is non-negative, so draw it uniformly in [0, max amplitude of Anna].
    random_amp = rng.uniform(0, amp_anna.max(), size=amp_anna.shape)
    # Phase is an angle, so draw it uniformly in [-pi, pi).
    random_phase = rng.uniform(-np.pi, np.pi, size=phase_anna.shape)

    random_amp_anna_phase = image_from_amplitude_phase(random_amp, phase_anna)
    anna_amp_random_phase = image_from_amplitude_phase(amp_anna, random_phase)

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))

    axes[0].imshow(anna, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Anna - Original")
    axes[0].axis("off")

    axes[1].imshow(random_amp_anna_phase, cmap="gray")
    axes[1].set_title("Random Amplitude + Anna Phase")
    axes[1].axis("off")

    axes[2].imshow(anna_amp_random_phase, cmap="gray")
    axes[2].set_title("Anna Amplitude + Random Phase")
    axes[2].axis("off")

    plt.tight_layout()
    plt.show()

    return random_amp_anna_phase, anna_amp_random_phase


def shift_fractional(img, dx, dy, wrap=True):
    """Shift img by (dx, dy) with dx, dy in [0, 1) using bilinear interpolation.

    dx moves the content along the columns (x axis) and dy along the rows (y axis).
    The output pixel g(y, x) samples the source at f(y - dy, x - dx), which lies
    between the four pixels (y-1, x-1), (y-1, x), (y, x-1), (y, x). Formula (*)
    from the assignment is applied with those four neighbours:

        g = (1-dx)(1-dy) f(y, x) + dx (1-dy) f(y, x-1)
          + (1-dx) dy f(y-1, x) + dx dy f(y-1, x-1)

    With wrap=True the image is treated as periodic (circular shift), so no
    content is lost. With wrap=False pixels that come from outside the image
    are set to 0. The output has the same shape as the input.
    """
    if not (0 <= dx < 1 and 0 <= dy < 1):
        raise ValueError("dx and dy must be in [0, 1)")

    if wrap:
        up = np.roll(img, 1, axis=0)
        left = np.roll(img, 1, axis=1)
        up_left = np.roll(up, 1, axis=1)
    else:
        up = np.zeros_like(img)
        up[1:, :] = img[:-1, :]
        left = np.zeros_like(img)
        left[:, 1:] = img[:, :-1]
        up_left = np.zeros_like(img)
        up_left[1:, 1:] = img[:-1, :-1]

    return ((1 - dx) * (1 - dy) * img
            + dx * (1 - dy) * left
            + (1 - dx) * dy * up
            + dx * dy * up_left)


def shift_image(img, dx, dy, wrap=True):
    """Shift img by an arbitrary real (dx, dy).

    The shift is split into an integer part, done by moving whole pixels, and a
    fractional part in [0, 1), done by shift_fractional. Negative shifts work
    because floor() is used for the split.
    """
    ix, iy = int(np.floor(dx)), int(np.floor(dy))
    fx, fy = dx - ix, dy - iy

    if wrap:
        shifted = np.roll(np.roll(img, iy, axis=0), ix, axis=1)
    else:
        H, W = img.shape
        shifted = np.zeros_like(img)
        shifted[max(iy, 0):H + min(iy, 0), max(ix, 0):W + min(ix, 0)] = \
            img[max(-iy, 0):H - max(iy, 0), max(-ix, 0):W - max(ix, 0)]

    return shift_fractional(shifted, fx, fy, wrap)


def q4_a():
    # Demonstration of the sub-pixel shift on cameraman: the result is slightly
    # blurred because every output pixel is a weighted mix of 4 neighbours.
    img = load_gray("cameraman.jpg") / 255
    shifted = shift_fractional(img, 0.5, 0.5)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.5))
    axes[0].imshow(img, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original")
    axes[0].axis("off")
    axes[1].imshow(shifted, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Shifted by [dx, dy] = [0.5, 0.5] (bilinear)")
    axes[1].axis("off")
    plt.tight_layout()
    plt.show()


def q4_b():
    # Demonstration of the general shift with a mixed integer + fractional shift.
    img = load_gray("cameraman.jpg") / 255
    shifted = shift_image(img, 20.5, -10.25)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.5))
    axes[0].imshow(img, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original")
    axes[0].axis("off")
    axes[1].imshow(shifted, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Shifted by [dx, dy] = [20.5, -10.25]")
    axes[1].axis("off")
    plt.tight_layout()
    plt.show()


def q4_c():
    img = load_gray("cameraman.jpg") / 255
    dx, dy = 170.3, 130.8

    shifted_wrap = shift_image(img, dx, dy, wrap=True)
    shifted_zero = shift_image(img, dx, dy, wrap=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    axes[0].imshow(img, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"Original ({img.shape[1]}x{img.shape[0]})")
    axes[0].axis("off")
    axes[1].imshow(shifted_wrap, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"Shifted by [{dx}, {dy}] - circular")
    axes[1].axis("off")
    axes[2].imshow(shifted_zero, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title(f"Shifted by [{dx}, {dy}] - zero fill")
    axes[2].axis("off")
    plt.tight_layout()
    plt.show()

    return shifted_wrap


def make_mask1(shape, center=(250, 235), radius=120):
    """Lower half-disc mask: 1 inside the half-disc below the center, 0 elsewhere.

    center is given as (x, y) in pixel coordinates.
    """
    H, W = shape
    cx, cy = center
    y, x = np.mgrid[0:H, 0:W]
    inside_disc = (x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2
    lower_half = y >= cy
    return (inside_disc & lower_half).astype(np.float64)


def q4_d():
    brad = plt.imread("Brad.jpg")
    mask1 = make_mask1(brad.shape)

    plt.figure(figsize=(6, 6))
    plt.imshow(mask1, cmap="gray", vmin=0, vmax=1)
    plt.title("mask1 - Lower Half-Disc Around the Face")
    plt.axis("off")
    plt.tight_layout()
    plt.show()

    return mask1


def get_brad_win():
    """Brad.jpg in [0, 1] masked by mask1 (used by q4_e, q4_f, q4_g)."""
    brad = plt.imread("Brad.jpg").astype(np.float64) / 255
    return brad * make_mask1(brad.shape)


def q4_e():
    brad_win = get_brad_win()

    plt.figure(figsize=(6, 6))
    plt.imshow(brad_win, cmap="gray", vmin=0, vmax=1)
    plt.title("brad_win - Brad Masked by mask1")
    plt.axis("off")
    plt.tight_layout()
    plt.show()

    return brad_win


def rotation_source_coords(shape, angle_deg):
    """For every pixel of the rotated image, return the (ys, xs) source coordinates.

    The rotation is about the image center by angle_deg degrees using the matrix
    [[cos, -sin], [sin, cos]]. To avoid holes, the mapping is done backwards:
    each destination pixel is sent through the inverse matrix (its transpose)
    to find where it comes from in the source image. The returned coordinates
    are real numbers; the caller decides how to sample them.
    """
    H, W = shape
    theta = np.deg2rad(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    cy, cx = (H - 1) / 2, (W - 1) / 2

    y, x = np.mgrid[0:H, 0:W]
    xd, yd = x - cx, y - cy

    # Inverse rotation: source = R(theta)^T * destination
    xs = c * xd + s * yd + cx
    ys = -s * xd + c * yd + cy
    return ys, xs


def rotate_nearest(img, angle_deg):
    """Rotate img about its center by angle_deg using nearest-neighbour sampling.

    Non-integer source coordinates are rounded to the closest pixel. Destination
    pixels whose source falls outside the image are set to 0. Output shape equals
    input shape.
    """
    H, W = img.shape
    ys, xs = rotation_source_coords(img.shape, angle_deg)

    ys_i = np.rint(ys).astype(int)
    xs_i = np.rint(xs).astype(int)
    valid = (ys_i >= 0) & (ys_i < H) & (xs_i >= 0) & (xs_i < W)

    out = np.zeros_like(img)
    out[valid] = img[ys_i[valid], xs_i[valid]]
    return out


# Display window for the rotated brad_win figures. The half-disc stays inside
# this region for every angle, so cropping the display loses nothing and makes
# the pixel-level artifacts visible at a normal figure size.
BRAD_VIEW = (slice(100, 420), slice(100, 420))


def show_rotations(brad_win, rotate_fn, method_name):
    """One row: brad_win rotated by 45, 60 and 90 degrees with rotate_fn."""
    angles = [45, 60, 90]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))

    # interpolation="nearest" shows the actual pixels; matplotlib's default
    # smoothing would hide the staircase edges we want to look at.
    for ax, angle in zip(axes, angles):
        rotated = rotate_fn(brad_win, angle)
        ax.imshow(rotated[BRAD_VIEW], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"Rotated {angle} deg - {method_name}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def q4_f():
    brad_win = get_brad_win()
    show_rotations(brad_win, rotate_nearest, "Nearest Neighbour")


def rotate_bilinear(img, angle_deg):
    """Rotate img about its center by angle_deg using bilinear interpolation.

    Each destination pixel is mapped back to real source coordinates (ys, xs).
    With i = floor(ys), j = floor(xs) and fractional parts dy, dx, formula (*)
    from the assignment is applied to the four surrounding pixels:

        g = (1-dx)(1-dy) f(i, j) + dx (1-dy) f(i, j+1)
          + (1-dx) dy f(i+1, j) + dx dy f(i+1, j+1)

    Destination pixels whose source falls outside the image are set to 0. On
    the last row/column the (i+1, j+1) neighbours are clamped to the image; they
    then carry zero weight, so this only avoids an index error. Output shape
    equals input shape.
    """
    H, W = img.shape
    ys, xs = rotation_source_coords(img.shape, angle_deg)

    valid = (ys >= 0) & (ys <= H - 1) & (xs >= 0) & (xs <= W - 1)
    ys, xs = ys[valid], xs[valid]

    i = np.floor(ys).astype(int)
    j = np.floor(xs).astype(int)
    dy = ys - i
    dx = xs - j
    i1 = np.minimum(i + 1, H - 1)
    j1 = np.minimum(j + 1, W - 1)

    out = np.zeros_like(img)
    out[valid] = ((1 - dx) * (1 - dy) * img[i, j]
                  + dx * (1 - dy) * img[i, j1]
                  + (1 - dx) * dy * img[i1, j]
                  + dx * dy * img[i1, j1])
    return out


def q4_g():
    brad_win = get_brad_win()
    show_rotations(brad_win, rotate_bilinear, "Bilinear")


def keyboard_binary():
    """Recompute the binary keyboard image of section 5.d (sum of the two line
    erosions, thresholded at 0.2) so that parts B and C can start from it."""
    img = load_gray("keyboard.jpg") / 255

    vertical_line = np.ones((8, 1), dtype=bool)
    horizontal_line = np.ones((1, 8), dtype=bool)

    sum_img = erode(img, vertical_line) + erode(img, horizontal_line)
    return (sum_img > 0.2).astype(np.float64)


def median_filter(img, size):
    """Median filter with a size x size neighbourhood (edge padding).

    For an even size the window is placed with size//2 - 1 pixels before and
    size//2 pixels after the center pixel, in both axes.
    """
    before = size // 2 - 1 if size % 2 == 0 else size // 2
    after = size - 1 - before
    padded = np.pad(img, ((before, after), (before, after)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    return np.median(windows, axis=(-2, -1))


def q5_b_e():
    binary_img = keyboard_binary()
    inverted = 1 - binary_img
    filtered = median_filter(inverted, 8)

    fig, axes = plt.subplots(3, 1, figsize=(12, 15))

    axes[0].imshow(binary_img, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Binary Image from 5.d")
    axes[0].axis("off")

    axes[1].imshow(inverted, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Logical NOT")
    axes[1].axis("off")

    axes[2].imshow(filtered, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Median Filter 8x8")
    axes[2].axis("off")

    plt.tight_layout()
    plt.show()

    return filtered


def keys_median():
    """Section 5.e result without plotting: NOT of the 5.d binary image, median 8x8."""
    return median_filter(1 - keyboard_binary(), 8)


def q5_c_f():
    filtered = keys_median()
    square = np.ones((8, 8), dtype=bool)
    eroded = erode(filtered, square)

    fig, axes = plt.subplots(2, 1, figsize=(12, 10))

    axes[0].imshow(filtered, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Median Filtered Keys (5.e)")
    axes[0].axis("off")

    axes[1].imshow(eroded, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Eroded with 8x8 Square")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()

    return eroded


def keys_eroded():
    """Section 5.f result without plotting: 5.e keys eroded with an 8x8 square."""
    return erode(keys_median(), np.ones((8, 8), dtype=bool))


def sharpen(img, radius=1, percent=80):
    """Unsharp masking, the Python equivalent of MATLAB's imsharpen.

    A Gaussian-blurred copy (standard deviation = radius) is subtracted from the
    image and the difference is added back scaled by percent/100. The defaults
    match imsharpen's defaults (Radius=1, Amount=0.8). Input is uint8; output is
    a uint8 array of the same shape.
    """
    pil_img = Image.fromarray(img)
    sharpened = pil_img.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=0))
    return np.array(sharpened)


def q5_c_g():
    keyboard = plt.imread("keyboard.jpg")           # uint8, as loaded by imread
    mask = keys_eroded().astype(np.uint8)            # 0/1 mask in the same dtype
    keys_only = keyboard * mask                      # uint8 * uint8, no overflow since mask is 0/1
    sharpened = sharpen(keys_only)

    fig, axes = plt.subplots(2, 1, figsize=(12, 10))

    axes[0].imshow(keys_only, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original x Eroded Mask (uint8)")
    axes[0].axis("off")

    axes[1].imshow(sharpened, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Sharpened (Unsharp Mask, radius=1, amount=0.8)")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()

    return sharpened


def q5_c_h():
    keyboard = plt.imread("keyboard.jpg")
    mask = keys_eroded().astype(np.uint8)
    sharpened = sharpen(keyboard * mask)

    # Histogram of the pixels inside the keys only: the key background forms a
    # dark cluster below ~48 and the letters spread above it, so the threshold
    # is placed in the valley between them.
    T = 60
    inside_keys = sharpened[mask == 1]
    letters = (sharpened > T).astype(np.float64)

    fig, axes = plt.subplots(2, 1, figsize=(12, 10))

    axes[0].hist(inside_keys, bins=64, range=(0, 256), color="gray")
    axes[0].axvline(T, color="red", linestyle="--", label=f"T = {T}")
    axes[0].set_yscale("log")
    axes[0].set_title("Histogram of the Sharpened Image Inside the Keys (log scale)")
    axes[0].set_xlabel("gray level")
    axes[0].set_ylabel("count")
    axes[0].legend()

    axes[1].imshow(letters, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"Final Result - Letters Only (threshold T = {T})")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()

    return letters


q1_a()
q1_b()
q1_c()
q1_d()
q1_e()

q2_a()
q2_b()
q2_c()
q2_d()
q2_e()
q2_f()

q3_a()
q3_b()
q3_c()

q4_a()
q4_b()
q4_c()
q4_d()
q4_e()
q4_f()
q4_g()

q5_a_a()
q5_a_b()
q5_a_c()
q5_a_d()

q5_b_e()
q5_c_f()
q5_c_g()
q5_c_h()
