import numpy as np
import pywt
from PIL import Image
from scipy.fft import dctn, idctn

try:
    from src.utils import (
        compute_ber,
        compute_nc,
        compute_psnr,
        compute_ssim,
        generate_watermark,
        load_test_images,
        scramble_watermark,
        unscramble_watermark,
    )
except ImportError:
    from utils import (
        compute_ber,
        compute_nc,
        compute_psnr,
        compute_ssim,
        generate_watermark,
        load_test_images,
        scramble_watermark,
        unscramble_watermark,
    )


# =============================================================================
# 1. YÖNTEM: ANAHTARLI KÖR LSB (UZAMSAL ALAN)
# =============================================================================
def embed_lsb(image: np.ndarray, wm: np.ndarray, key: int) -> np.ndarray:
    """Anahtarla seçilen piksel konumlarının en önemsiz bitine (LSB) filigran gömer."""
    bits = scramble_watermark(wm, key)
    flat = image.flatten().copy()

    rng = np.random.default_rng(seed=key + 101)
    indices = rng.choice(flat.size, size=bits.size, replace=False)

    flat[indices] = (flat[indices] & np.uint8(0xFE)) | bits
    return flat.reshape(image.shape)


def extract_lsb(image: np.ndarray, wm_shape: tuple[int, int], key: int) -> np.ndarray:
    """Anahtarla seçilen piksel konumlarının son bitini okuyarak filigranı çıkarır."""
    n_bits = wm_shape[0] * wm_shape[1]
    flat = image.flatten()

    rng = np.random.default_rng(seed=key + 101)
    indices = rng.choice(flat.size, size=n_bits, replace=False)

    extracted_bits = (flat[indices] & np.uint8(1)).astype(np.uint8)
    return unscramble_watermark(extracted_bits, wm_shape, key)


# =============================================================================
# 2. YÖNTEM: ANAHTARLI KÖR 8x8 DCT (FREKANS ALANI)
# =============================================================================
def embed_dct(
    image: np.ndarray, wm: np.ndarray, key: int, delta: float = 50.0
) -> np.ndarray:
    """8x8 bloklarda orta frekans DCT katsayı çiftini ((2,3) ve (3,2)) ayarlar."""
    bits = scramble_watermark(wm, key)
    img_f = image.astype(np.float64).copy()
    h, w = img_f.shape
    blocks_r, blocks_c = h // 8, w // 8
    total_blocks = blocks_r * blocks_c

    rng = np.random.default_rng(seed=key + 202)
    block_indices = rng.choice(total_blocks, size=bits.size, replace=False)

    for idx, bit in zip(block_indices, bits):
        br, bc = divmod(int(idx), blocks_c)
        r0, c0 = br * 8, bc * 8
        block = img_f[r0 : r0 + 8, c0 : c0 + 8]

        dct_b = dctn(block, type=2, norm="ortho")
        c1, c2 = dct_b[2, 3], dct_b[3, 2]

        if bit == 1:
            if (c1 - c2) < delta:
                shift = (delta - (c1 - c2)) / 2.0
                dct_b[2, 3] = c1 + shift
                dct_b[3, 2] = c2 - shift
        else:
            if (c2 - c1) < delta:
                shift = (delta - (c2 - c1)) / 2.0
                dct_b[3, 2] = c2 + shift
                dct_b[2, 3] = c1 - shift

        img_f[r0 : r0 + 8, c0 : c0 + 8] = idctn(dct_b, type=2, norm="ortho")

    return np.clip(np.rint(img_f), 0, 255).astype(np.uint8)


def extract_dct(image: np.ndarray, wm_shape: tuple[int, int], key: int) -> np.ndarray:
    """Anahtarla seçilen 8x8 DCT bloklarından orta frekans farkına göre bit çıkarır."""
    n_bits = wm_shape[0] * wm_shape[1]
    img_f = image.astype(np.float64)
    h, w = img_f.shape
    blocks_r, blocks_c = h // 8, w // 8
    total_blocks = blocks_r * blocks_c

    rng = np.random.default_rng(seed=key + 202)
    block_indices = rng.choice(total_blocks, size=n_bits, replace=False)

    extracted_bits = np.zeros(n_bits, dtype=np.uint8)
    for i, idx in enumerate(block_indices):
        br, bc = divmod(int(idx), blocks_c)
        r0, c0 = br * 8, bc * 8
        block = img_f[r0 : r0 + 8, c0 : c0 + 8]

        dct_b = dctn(block, type=2, norm="ortho")
        extracted_bits[i] = 1 if dct_b[2, 3] >= dct_b[3, 2] else 0

    return unscramble_watermark(extracted_bits, wm_shape, key)


# =============================================================================
# 3. YÖNTEM: ANAHTARLI KÖR DWT-SVD-QIM (HİBRİT ALAN)
# =============================================================================
def embed_dwt_svd(
    image: np.ndarray, wm: np.ndarray, key: int, q_step: float = 110.0
) -> np.ndarray:
    """1-seviye Haar DWT (LL alt bandı) 8x8 bloklarının en büyük tekil değerine QIM uygular."""
    bits = scramble_watermark(wm, key)
    ll, (lh, hl, hh) = pywt.dwt2(image.astype(np.float64), "haar")
    ll_mod = ll.copy()

    blocks_r, blocks_c = ll_mod.shape[0] // 8, ll_mod.shape[1] // 8
    max_s0 = 8.0 * 510.0  # 8-bit tam beyaz blok için üst sınır

    for idx, bit in enumerate(bits):
        br, bc = divmod(idx, blocks_c)
        r0, c0 = br * 8, bc * 8
        block = ll_mod[r0 : r0 + 8, c0 : c0 + 8]

        u, s, vt = np.linalg.svd(block, full_matrices=False)
        s0 = s[0]

        if bit == 0:
            s0_new = q_step * np.round(s0 / q_step)
        else:
            s0_new = q_step * np.round((s0 - q_step / 2.0) / q_step) + (q_step / 2.0)

        if s0_new < 0.0:
            s0_new = 0.0 if bit == 0 else q_step / 2.0
        elif s0_new > max_s0:
            s0_new -= q_step

        s[0] = s0_new
        ll_mod[r0 : r0 + 8, c0 : c0 + 8] = (u * s) @ vt

    rec = pywt.idwt2((ll_mod, (lh, hl, hh)), "haar")
    return np.clip(np.rint(rec), 0, 255).astype(np.uint8)


def extract_dwt_svd(
    image: np.ndarray, wm_shape: tuple[int, int], key: int, q_step: float = 110.0
) -> np.ndarray:
    """Haar DWT LL alt bandındaki 8x8 blokların en büyük tekil değerinden kör QIM çıkarma yapar."""
    n_bits = wm_shape[0] * wm_shape[1]
    ll, _ = pywt.dwt2(image.astype(np.float64), "haar")
    blocks_c = ll.shape[1] // 8

    extracted_bits = np.zeros(n_bits, dtype=np.uint8)
    for idx in range(n_bits):
        br, bc = divmod(idx, blocks_c)
        r0, c0 = br * 8, bc * 8
        block = ll[r0 : r0 + 8, c0 : c0 + 8]

        s0 = np.linalg.svd(block, compute_uv=False)[0]
        rem = (s0 % q_step) / q_step
        extracted_bits[idx] = 1 if (0.25 <= rem < 0.75) else 0

    return unscramble_watermark(extracted_bits, wm_shape, key)


# =============================================================================
# 4. EK GÜVENLİK DENEYİ: SAF SVD YANLIŞ POZİTİF (FALSE-POSITIVE) AÇIĞI
# =============================================================================
def test_svd_false_positive(unwatermarked_image: np.ndarray, fake_wm: np.ndarray) -> dict:
    """
    Hiç filigran gömülmemiş bir görüntüden, saldırganın yalnızca kendi sahte
    logosunun U_f ve V_f matrislerini sunarak sahte filigran çıkarabildiğini gösterir.
    """
    ll_clean, _ = pywt.dwt2(unwatermarked_image.astype(np.float64), "haar")
    _, s_clean, _ = np.linalg.svd(ll_clean, full_matrices=False)

    # Saldırganın sahte logosunu LL boyutuna (256x256) ölçekle
    fake_256 = np.asarray(
        Image.fromarray((fake_wm * 255).astype(np.uint8)).resize(
            ll_clean.shape, Image.Resampling.NEAREST
        ),
        dtype=np.float64,
    )
    u_fake, _, vt_fake = np.linalg.svd(fake_256, full_matrices=False)

    # Doğrulayıcı, temiz görüntünün tekil değerleri ile saldırganın U_f, V_f matrislerini birleştirir
    forged_256 = (u_fake * s_clean) @ vt_fake
    forged_32 = np.asarray(
        Image.fromarray(
            np.clip(
                255.0 * (forged_256 - forged_256.min()) / (np.ptp(forged_256) + 1e-12),
                0,
                255,
            ).astype(np.uint8)
        ).resize(fake_wm.shape, Image.Resampling.BILINEAR),
        dtype=np.float64,
    )

    # İkili eşikleme ile sahte çıkarım başarısını ölç
    forged_bin = (forged_32 >= np.mean(forged_32)).astype(np.uint8)
    nc_score = compute_nc(fake_wm, forged_bin)
    ber_score = compute_ber(fake_wm, forged_bin)
    return {
        "forged_wm": forged_bin,
        "nc": nc_score,
        "ber": ber_score,
    }


if __name__ == "__main__":
    # Saldırısız hızlı doğrulama testi
    images = load_test_images()
    img = images["Astronaut"]
    wm = generate_watermark(32)
    key = 20261220

    methods = [
        ("LSB", embed_lsb, extract_lsb),
        ("DCT", embed_dct, extract_dct),
        ("DWT-SVD", embed_dwt_svd, extract_dwt_svd),
    ]

    print("=== Saldırısız Gömme ve Kör Çıkarma Testi (Astronaut) ===")
    for name, emb_fn, ext_fn in methods:
        wm_img = emb_fn(img, wm, key)
        rec_wm = ext_fn(wm_img, wm.shape, key)
        print(
            f"{name:8s} | PSNR: {compute_psnr(img, wm_img):6.2f} dB | "
            f"SSIM: {compute_ssim(img, wm_img):.4f} | "
            f"BER: {compute_ber(wm, rec_wm):.4f} | NC: {compute_nc(wm, rec_wm):.4f}"
        )

    # Ek Güvenlik Testi: Filigransız görüntüde sahte logo çıkarımı
    fp_res = test_svd_false_positive(img, wm)
    print("\n=== Saf SVD Yanlış Pozitif (False-Positive) Güvenlik Testi ===")
    print(
        f"FİLİGRANSIZ görüntüden sahte logo çıkarımı -> "
        f"NC: {fp_res['nc']:.4f} | BER: {fp_res['ber']:.4f}"
    )