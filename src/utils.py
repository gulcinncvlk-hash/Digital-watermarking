import numpy as np
from PIL import Image
from skimage import data
from skimage.metrics import structural_similarity as ssim_metric


def _to_grayscale_512(img_array: np.ndarray) -> np.ndarray:
    """Görüntüyü merkezden kare kırparak 512x512 gri tonlamalı matrise çevirir."""
    pil_img = Image.fromarray(img_array).convert("L")
    w, h = pil_img.size

    if w != h:
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        pil_img = pil_img.crop((left, top, left + side, top + side))

    if pil_img.size != (512, 512):
        pil_img = pil_img.resize((512, 512), Image.Resampling.BICUBIC)

    return np.asarray(pil_img, dtype=np.uint8)


def load_test_images() -> dict[str, np.ndarray]:
    """3 farklı dokusal karakterde standart 512x512 test görüntüsü yükler."""
    return {
        "Camera": _to_grayscale_512(data.camera()),
        "Astronaut": _to_grayscale_512(data.astronaut()),
        "Chelsea": _to_grayscale_512(data.chelsea()),
    }


def generate_watermark(size: int = 32) -> np.ndarray:
    """32x32 (1024 bit) boyutunda kalkan desenli ikili filigran üretir."""
    wm = np.zeros((size, size), dtype=np.uint8)

    # Dış çerçeve
    wm[0:2, :] = 1
    wm[-2:, :] = 1
    wm[:, 0:2] = 1
    wm[:, -2:] = 1

    # İç kalkan deseni
    center = (size - 1) / 2.0
    for r in range(size):
        for c in range(size):
            dist = abs(r - center) + abs(c - center)
            if 6.0 <= dist <= 11.5:
                wm[r, c] = 1

    # Merkez artı (+) işareti
    mid = size // 2
    wm[mid - 3 : mid + 3, mid - 1 : mid + 1] = 1
    wm[mid - 1 : mid + 1, mid - 3 : mid + 3] = 1

    return wm


def scramble_watermark(wm: np.ndarray, key: int) -> np.ndarray:
    """Gizli anahtar ile filigran bitlerini XOR maskeler ve karıştırır."""
    flat = wm.flatten().astype(np.uint8)
    n = flat.size
    rng = np.random.default_rng(seed=key)

    xor_mask = rng.integers(0, 2, size=n, dtype=np.uint8)
    perm = rng.permutation(n)

    masked = np.bitwise_xor(flat, xor_mask)
    return masked[perm]


def unscramble_watermark(scrambled: np.ndarray, shape: tuple[int, int], key: int) -> np.ndarray:
    """Gizli anahtar ile karıştırılmış bitleri orijinal 2D logoya geri döndürür."""
    flat = scrambled.flatten().astype(np.uint8)
    n = flat.size
    rng = np.random.default_rng(seed=key)

    xor_mask = rng.integers(0, 2, size=n, dtype=np.uint8)
    perm = rng.permutation(n)

    unpermuted = np.empty_like(flat)
    unpermuted[perm] = flat
    recovered = np.bitwise_xor(unpermuted, xor_mask)

    return recovered.reshape(shape)


def compute_psnr(original: np.ndarray, watermarked: np.ndarray) -> float:
    """Görünmezlik ölçütü: Tepe Sinyal-Gürültü Oranı (dB)."""
    orig = original.astype(np.float64)
    wm_img = watermarked.astype(np.float64)
    mse = np.mean((orig - wm_img) ** 2)
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def compute_ssim(original: np.ndarray, watermarked: np.ndarray) -> float:
    """Görünmezlik ölçütü: Yapısal Benzerlik İndeksi [0, 1]."""
    return float(ssim_metric(original, watermarked, data_range=255))


def compute_ber(wm_true: np.ndarray, wm_extracted: np.ndarray) -> float:
    """Dayanıklılık ölçütü: Bit Hata Oranı (0 = hatasız, 0.5 = tamamen bozulmuş)."""
    t = wm_true.flatten().astype(np.uint8)
    e = wm_extracted.flatten().astype(np.uint8)
    return float(np.mean(t != e))


def compute_nc(wm_true: np.ndarray, wm_extracted: np.ndarray) -> float:
    """Dayanıklılık ölçütü: Normalize Edilmiş Korelasyon [0, 1]."""
    t = wm_true.flatten().astype(np.float64)
    e = wm_extracted.flatten().astype(np.float64)
    denom = np.linalg.norm(t) * np.linalg.norm(e)
    if denom == 0.0:
        return 0.0
    return float(np.dot(t, e) / denom)


if __name__ == "__main__":
    images = load_test_images()
    for name, img in images.items():
        print(f"Görüntü hazır: {name:10s} | Boyut: {img.shape}")

    wm = generate_watermark(32)
    secret_key = 20261220
    scrambled = scramble_watermark(wm, secret_key)

    rec_ok = unscramble_watermark(scrambled, wm.shape, secret_key)
    rec_bad = unscramble_watermark(scrambled, wm.shape, secret_key + 1)

    print(f"Doğru anahtar -> BER: {compute_ber(wm, rec_ok):.4f} | NC: {compute_nc(wm, rec_ok):.4f}")
    print(f"Yanlış anahtar -> BER: {compute_ber(wm, rec_bad):.4f} | NC: {compute_nc(wm, rec_bad):.4f}")