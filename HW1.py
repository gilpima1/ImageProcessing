import matplotlib.pyplot as plt
import numpy as np
from PIL import Image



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

q5_a_a()
q5_a_b()
q5_a_c()
q5_a_d()