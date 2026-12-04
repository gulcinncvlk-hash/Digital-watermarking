import os
import matplotlib
matplotlib.use("Agg")  # Ekranda pencere açmadan doğrudan dosyaya kaydet
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.algorithms import (
    embed_dct,
    embed_dwt_svd,
    embed_lsb,
    extract_dct,
    extract_dwt_svd,
    extract_lsb,
    test_svd_false_positive,
)
from src.attacks import attack_jpeg, get_attack_suite
from src.utils import (
    compute_ber,
    compute_nc,
    compute_psnr,
    compute_ssim,
    generate_watermark,
    load_test_images,
)

RESULTS_DIR = "results"
SECRET_KEY = 20261220
WM_SIZE = 32


def configure_siu_plot_style() -> None:
    """SİU bildiri kurallarına uygun 8 punto grafik stilini ayarlar."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "figure.dpi": 300,
            "savefig.dpi": 300,
        }
    )


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    configure_siu_plot_style()

    images = load_test_images()
    wm = generate_watermark(WM_SIZE)
    attacks = get_attack_suite()

    methods = [
        ("LSB", embed_lsb, extract_lsb),
        ("DCT", embed_dct, extract_dct),
        ("DWT-SVD", embed_dwt_svd, extract_dwt_svd),
    ]

    # -------------------------------------------------------------------------
    # 1. GÖRÜNMEZLİK VE SALDIRI DAYANIKLILIĞI DENEYLERİ (3 görüntü x 3 yöntem x 10 senaryo)
    # -------------------------------------------------------------------------
    imperceptibility_rows = []
    robustness_rows = []
    watermarked_cache: dict[tuple[str, str], np.ndarray] = {}

    for img_name, img in images.items():
        for method_name, emb_fn, ext_fn in methods:
            wm_img = emb_fn(img, wm, SECRET_KEY)
            watermarked_cache[(img_name, method_name)] = wm_img

            imperceptibility_rows.append(
                {
                    "Görüntü": img_name,
                    "Yöntem": method_name,
                    "PSNR (dB)": compute_psnr(img, wm_img),
                    "SSIM": compute_ssim(img, wm_img),
                }
            )

            for attack_name, attack_fn in attacks:
                attacked_img = attack_fn(wm_img)
                extracted_wm = ext_fn(attacked_img, wm.shape, SECRET_KEY)
                robustness_rows.append(
                    {
                        "Görüntü": img_name,
                        "Yöntem": method_name,
                        "Saldırı": attack_name,
                        "BER": compute_ber(wm, extracted_wm),
                        "NC": compute_nc(wm, extracted_wm),
                    }
                )

    df_imp = pd.DataFrame(imperceptibility_rows)
    df_rob = pd.DataFrame(robustness_rows)

    df_imp.to_csv(os.path.join(RESULTS_DIR, "imperceptibility_full.csv"), index=False)
    df_rob.to_csv(os.path.join(RESULTS_DIR, "robustness_full.csv"), index=False)

    # 3 görüntünün ortalamasını içeren özet tablolar
    imp_summary = (
        df_imp.groupby("Yöntem", sort=False)[["PSNR (dB)", "SSIM"]].mean().reset_index()
    )
    imp_summary.to_csv(
        os.path.join(RESULTS_DIR, "imperceptibility_summary.csv"), index=False
    )

    attack_order = [name for name, _ in attacks]
    method_order = [name for name, _, _ in methods]

    rob_ber = (
        df_rob.pivot_table(index="Saldırı", columns="Yöntem", values="BER", aggfunc="mean")
        .reindex(index=attack_order, columns=method_order)
    )
    rob_nc = (
        df_rob.pivot_table(index="Saldırı", columns="Yöntem", values="NC", aggfunc="mean")
        .reindex(index=attack_order, columns=method_order)
    )
    rob_ber.to_csv(os.path.join(RESULTS_DIR, "robustness_ber_summary.csv"))
    rob_nc.to_csv(os.path.join(RESULTS_DIR, "robustness_nc_summary.csv"))

    # -------------------------------------------------------------------------
    # 2. GÜVENLİK TESTLERİ: YANLIŞ ANAHTAR (KERCKHOFFS) + SAF SVD YANLIŞ POZİTİF
    # -------------------------------------------------------------------------
    security_rows = []
    for method_name, _, ext_fn in methods:
        ber_list, nc_list = [], []
        for img_name in images:
            wm_img = watermarked_cache[(img_name, method_name)]
            wrong_wm = ext_fn(wm_img, wm.shape, SECRET_KEY + 999)
            ber_list.append(compute_ber(wm, wrong_wm))
            nc_list.append(compute_nc(wm, wrong_wm))
        security_rows.append(
            {
                "Test": f"Yanlış Anahtar ({method_name})",
                "Ortalama BER": float(np.mean(ber_list)),
                "Ortalama NC": float(np.mean(nc_list)),
            }
        )

    fp_ber_list, fp_nc_list = [], []
    for img_name, img in images.items():
        fp = test_svd_false_positive(img, wm)
        fp_ber_list.append(fp["ber"])
        fp_nc_list.append(fp["nc"])
    security_rows.append(
        {
            "Test": "Saf SVD Yanlış Pozitif (Filigransız Görüntü)",
            "Ortalama BER": float(np.mean(fp_ber_list)),
            "Ortalama NC": float(np.mean(fp_nc_list)),
        }
    )

    df_sec = pd.DataFrame(security_rows)
    df_sec.to_csv(os.path.join(RESULTS_DIR, "security_checks.csv"), index=False)

    # -------------------------------------------------------------------------
    # 3. JPEG KALİTE TARAMASI (Q=90'dan Q=10'a) -> ŞEKİL 1
    # -------------------------------------------------------------------------
    qualities = [90, 80, 70, 60, 50, 40, 30, 20, 10]
    jpeg_rows = []
    for q in qualities:
        for method_name, _, ext_fn in methods:
            bers = []
            for img_name in images:
                attacked = attack_jpeg(watermarked_cache[(img_name, method_name)], quality=q)
                rec = ext_fn(attacked, wm.shape, SECRET_KEY)
                bers.append(compute_ber(wm, rec))
            jpeg_rows.append(
                {"Kalite": q, "Yöntem": method_name, "BER": float(np.mean(bers))}
            )

    df_jpeg = pd.DataFrame(jpeg_rows)
    df_jpeg.to_csv(os.path.join(RESULTS_DIR, "jpeg_sweep.csv"), index=False)

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    styles = {
        "LSB": ("o--", "#d62728"),
        "DCT": ("s-", "#1f77b4"),
        "DWT-SVD": ("^-", "#2ca02c"),
    }
    for method_name, (marker_line, color) in styles.items():
        sub = df_jpeg[df_jpeg["Yöntem"] == method_name]
        ax.plot(
            sub["Kalite"],
            sub["BER"],
            marker_line,
            color=color,
            linewidth=1.3,
            markersize=4,
            label=method_name,
        )

    ax.invert_xaxis()  # Soldan sağa sıkıştırma şiddeti artsın (90 -> 10)
    ax.set_xlabel("Sıkıştırma Kalite Faktörü (Q)")
    ax.set_ylabel("Bit Hata Oranı")
    ax.set_ylim(-0.02, 0.56)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.9, label="Rastgele Sınır (0.50)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "fig1_jpeg_ber.png"), bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 4. TÜM SALDIRILARDA NC KARŞILAŞTIRMASI -> ŞEKİL 2
    # -------------------------------------------------------------------------
    short_labels = [
        "Saldırısız",
        "JPEG 70",
        "JPEG 50",
        "JPEG 30",
        "Gauss 0.01",
        "Gauss 0.03",
        "Tuz-Biber",
        "Medyan",
        "Kırpma %25",
        "Ölçek %50",
    ]
    x = np.arange(len(attack_order))
    width = 0.26

    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    colors = {"LSB": "#d62728", "DCT": "#1f77b4", "DWT-SVD": "#2ca02c"}
    for idx, method_name in enumerate(method_order):
        ax.bar(
            x + (idx - 1) * width,
            rob_nc[method_name].values,
            width=width,
            label=method_name,
            color=colors[method_name],
            edgecolor="black",
            linewidth=0.4,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=25, ha="right")
    ax.set_xlabel("Uygulanan Ağ ve Sinyal İşleme Saldırısı")
    ax.set_ylabel("Normalize Edilmiş Korelasyon")
    ax.set_ylim(0.0, 1.08)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=3, loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(
        os.path.join(RESULTS_DIR, "fig2_attack_comparison.png"), bbox_inches="tight"
    )
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 5. GÖRSEL FİLİGRAN ÇIKARIM ÖRNEKLERİ (Astronaut) -> ŞEKİL 3
    # -------------------------------------------------------------------------
    sample_attacks = [
        ("JPEG (Q=50)", dict(attacks)["JPEG (Q=50)"]),
        ("Gauss (sigma=0.03)", dict(attacks)["Gauss (sigma=0.03)"]),
        ("Kırpma (%25)", dict(attacks)["Kırpma (%25)"]),
    ]
    fig, axes = plt.subplots(len(sample_attacks), 4, figsize=(5.2, 3.8))
    col_titles = ["Orijinal", "LSB", "DCT", "DWT-SVD"]

    for r_idx, (atk_name, atk_fn) in enumerate(sample_attacks):
        axes[r_idx, 0].imshow(wm, cmap="gray", vmin=0, vmax=1)
        axes[r_idx, 0].set_ylabel(atk_name, fontsize=7.5)
        axes[r_idx, 0].set_xticks([])
        axes[r_idx, 0].set_yticks([])

        for c_idx, (method_name, _, ext_fn) in enumerate(methods, start=1):
            wm_img = watermarked_cache[("Astronaut", method_name)]
            rec = ext_fn(atk_fn(wm_img), wm.shape, SECRET_KEY)
            ber_v = compute_ber(wm, rec)
            axes[r_idx, c_idx].imshow(rec, cmap="gray", vmin=0, vmax=1)
            axes[r_idx, c_idx].set_xlabel(f"Hata: {ber_v:.2f}", fontsize=7)
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    for c_idx, title in enumerate(col_titles):
        axes[0, c_idx].set_title(title, fontsize=8)

    fig.tight_layout()
    fig.savefig(
        os.path.join(RESULTS_DIR, "fig3_visual_comparison.png"), bbox_inches="tight"
    )
    plt.close(fig)

    # -------------------------------------------------------------------------
    # TERMİNAL ÖZET ÇIKTISI
    # -------------------------------------------------------------------------
    pd.set_option("display.max_columns", 10)
    pd.set_option("display.width", 120)

    print("\n=== 1. GÖRÜNMEZLİK ÖZETİ (3 Görüntü Ortalaması) ===")
    print(imp_summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n=== 2. DAYANIKLILIK ÖZETİ: ORTALAMA BER (Düşük Daha İyi) ===")
    print(rob_ber.to_string(float_format=lambda v: f"{v:.4f}"))

    print("\n=== 3. DAYANIKLILIK ÖZETİ: ORTALAMA NC (Yüksek Daha İyi) ===")
    print(rob_nc.to_string(float_format=lambda v: f"{v:.4f}"))

    print("\n=== 4. GÜVENLİK TESTLERİ (3 Görüntü Ortalaması) ===")
    print(df_sec.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print(f"\nTüm tablolar ve 300 dpi grafikler '{RESULTS_DIR}/' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()