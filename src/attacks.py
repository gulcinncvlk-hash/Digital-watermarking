import io
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter

try:
    from src.utils import compute_psnr, load_test_images
except ImportError:
    from utils import compute_psnr, load_test_images


def attack_jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    """Bellek içi JPEG sıkıştırma (sosyal medya / ağ yeniden kodlama simülasyonu)."""
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    compressed = Image.open(buffer).convert("L")
    return np.asarray(compressed, dtype=np.uint8)


def attack_gaussian_noise(
    image: np.ndarray, sigma: float = 0.01, seed: int = 42
) -> np.ndarray:
    """[0, 1] ölçeğinde standart sapması sigma olan Gauss kanal gürültüsü ekler."""
    rng = np.random.default_rng(seed=seed)
    noise = rng.normal(loc=0.0, scale=sigma * 255.0, size=image.shape)
    noisy = image.astype(np.float64) + noise
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def attack_salt_pepper(
    image: np.ndarray, amount: float = 0.02, seed: int = 42
) -> np.ndarray:
    """Piksellerin belirli bir oranını rastgele siyah (0) veya beyaz (255) yapar."""
    rng = np.random.default_rng(seed=seed)
    out = image.copy()
    probs = rng.random(image.shape)

    out[probs < (amount / 2.0)] = 0
    out[(probs >= (amount / 2.0)) & (probs < amount)] = 255
    return out


def attack_median_filter(image: np.ndarray, size: int = 3) -> np.ndarray:
    """size x size pencereyle medyan yumuşatma filtresi uygular."""
    return median_filter(image, size=size).astype(np.uint8)


def attack_crop(image: np.ndarray, ratio: float = 0.25) -> np.ndarray:
    """Görüntünün sağ alt bölgesinden verilen alan oranında kırpma (siyah maskeleme) uygular."""
    out = image.copy()
    h, w = out.shape
    side_factor = np.sqrt(ratio)  # 0.25 alan -> kenarların 0.5'i (256x256)
    ch, cw = int(h * side_factor), int(w * side_factor)
    out[h - ch :, w - cw :] = 0
    return out


def attack_resize(image: np.ndarray, scale: float = 0.5) -> np.ndarray:
    """Görüntüyü küçültüp tekrar orijinal boyutuna ölçekler (bant genişliği optimizasyonu)."""
    h, w = image.shape
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    pil_img = Image.fromarray(image)
    down = pil_img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    up = down.resize((w, h), Image.Resampling.BICUBIC)
    return np.asarray(up, dtype=np.uint8)


def get_attack_suite() -> list[tuple[str, callable]]:
    """Deneyde kullanılacak tüm saldırı senaryolarını düzenli sırayla döndürür."""
    return [
        ("Saldırısız", lambda img: img.copy()),
        ("JPEG (Q=70)", lambda img: attack_jpeg(img, quality=70)),
        ("JPEG (Q=50)", lambda img: attack_jpeg(img, quality=50)),
        ("JPEG (Q=30)", lambda img: attack_jpeg(img, quality=30)),
        ("Gauss (sigma=0.01)", lambda img: attack_gaussian_noise(img, sigma=0.01)),
        ("Gauss (sigma=0.03)", lambda img: attack_gaussian_noise(img, sigma=0.03)),
        ("Tuz-Biber (%2)", lambda img: attack_salt_pepper(img, amount=0.02)),
        ("Medyan Filtre (3x3)", lambda img: attack_median_filter(img, size=3)),
        ("Kırpma (%25)", lambda img: attack_crop(img, ratio=0.25)),
        ("Ölçekleme (%50)", lambda img: attack_resize(img, scale=0.5)),
    ]


if __name__ == "__main__":
    img = load_test_images()["Astronaut"]
    print("=== Saldırı Simülasyonu Doğrulama Testi (Astronaut) ===")
    for name, fn in get_attack_suite():
        attacked = fn(img)
        psnr_val = compute_psnr(img, attacked)
        psnr_str = "Inf" if np.isinf(psnr_val) else f"{psnr_val:6.2f} dB"
        print(f"{name:22s} | Boyut: {attacked.shape} | Görüntü PSNR: {psnr_str}")