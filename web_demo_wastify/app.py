from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from flask import Flask, render_template, request, send_from_directory, url_for
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

KELAS = ["logam", "paper", "plastic"]
UKURAN = 640
MEDIAN_K = 3
CLAHE_CLIP = 2.0
PARAM = {
    "logam": dict(iterasi=5, tutup=15, tepi=0.5, inti=0.20),
    "paper": dict(iterasi=5, tutup=11, tepi=0.7, inti=0.25),
    "plastic": dict(iterasi=7, tutup=25, tepi=1.0, inti=0.15),
}
LEVEL = 16
JARAK = 1
ARAH = {0: (0, 1), 45: (-1, 1), 90: (-1, 0), 135: (-1, -1)}
KERNEL_SOBEL_X = np.array(
    [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32
)
KERNEL_SOBEL_Y = np.array(
    [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32
)
KERNEL_LAPLACIAN = np.array(
    [[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32
)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def baca(path, gray=False):
    """Membaca gambar (aman untuk path Windows). Hasil None jika gagal dibaca."""
    try:
        data = np.fromfile(str(path), np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    except Exception:
        return None


def letterbox(img, ukuran=UKURAN):
    """Ubah ke ukuran x ukuran tanpa mengubah proporsi. Return kanvas dan kotak area foto (x1, y1, x2, y2)."""
    h, w = img.shape[:2]
    skala = ukuran / max(h, w)
    nw, nh = max(1, round(w * skala)), max(1, round(h * skala))
    interpolasi = cv2.INTER_AREA if skala < 1 else cv2.INTER_CUBIC
    kecil = cv2.resize(img, (nw, nh), interpolation=interpolasi)
    kanvas = np.full((ukuran, ukuran, 3), 114, np.uint8)
    x0, y0 = (ukuran - nw) // 2, (ukuran - nh) // 2
    kanvas[y0:y0 + nh, x0:x0 + nw] = kecil
    return kanvas, (x0, y0, x0 + nw, y0 + nh)


def median_filter(img):
    return cv2.medianBlur(img, MEDIAN_K)


def clahe(img):
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def praproses(img):
    """Letterbox -> Median -> CLAHE. Return (hasil, kotak area foto, hasil letterbox saja)."""
    lb, kotak = letterbox(img)
    hasil = clahe(median_filter(lb))
    return hasil, kotak, lb


def elips(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def tebakan_awal(foto, kelas):
    """Langkah 2: mask awal GrabCut (GC_BGD, GC_FGD, GC_PR_BGD, GC_PR_FGD) dan penanda apakah ada bukti objek."""
    p = PARAM[kelas]
    h, w = foto.shape[:2]

    # Petunjuk 1: jarak warna Lab terhadap warna latar (median strip tepi gambar)
    lab = cv2.cvtColor(foto, cv2.COLOR_BGR2LAB).astype(np.float32)
    m = max(3, int(0.05 * min(h, w)))
    tepi_gbr = np.concatenate([lab[:m].reshape(-1, 3), lab[-m:].reshape(-1, 3),
                               lab[:, :m].reshape(-1, 3), lab[:, -m:].reshape(-1, 3)])
    latar = np.median(tepi_gbr, axis=0)
    median_l, median_a, median_b = latar
    jarak = np.linalg.norm(lab - latar, axis=2)
    warna_beda = np.percentile(jarak, 99) >= 12             # ada piksel yang warnanya cukup beda dari latar?
    jarak = cv2.GaussianBlur(cv2.normalize(jarak, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), (5, 5), 0)
    _, dari_warna = cv2.threshold(jarak, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Petunjuk 2: kerapatan tepi (Canny) - tidak tergantung warna, membantu logam, kertas putih, dan plastik transparan
    gray = cv2.GaussianBlur(cv2.cvtColor(foto, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    canny = cv2.Canny(gray, 40, 120)
    ada_tepi = (canny > 0).mean() >= 0.005                  # ada tepi yang cukup berarti?
    rapat = cv2.blur(canny, (31, 31))                       # rata-rata kerapatan tepi di sekitar piksel
    dari_tepi = ((rapat > 255 * 0.04) * 255).astype(np.uint8)

    # Gabungkan: warna saja, atau warna + tepi menurut bobot kelas
    kandidat = dari_warna.copy()
    if p["tepi"] > 0:
        kuat = ((rapat > 255 * 0.04 * (2 - p["tepi"])) * 255).astype(np.uint8)
        kandidat = cv2.bitwise_or(dari_warna, kuat)
    kandidat = cv2.morphologyEx(kandidat, cv2.MORPH_CLOSE, elips(p["tutup"]))
    kandidat = cv2.morphologyEx(kandidat, cv2.MORPH_OPEN, elips(7))

    # Susun mask awal
    mask = np.full((h, w), cv2.GC_PR_BGD, np.uint8)         # default: mungkin latar
    mask[kandidat > 0] = cv2.GC_PR_FGD                      # mungkin objek
    # Petunjuk 3: posisi. Area tengah dipastikan objek, tepi gambar dipastikan latar
    a, b = int(h * (0.5 - p["inti"] / 2)), int(h * (0.5 + p["inti"] / 2))
    c, d = int(w * (0.5 - p["inti"] / 2)), int(w * (0.5 + p["inti"] / 2))
    mask[a:b, c:d] = cv2.GC_FGD
    mask[:m, :] = cv2.GC_BGD
    mask[-m:, :] = cv2.GC_BGD
    mask[:, :m] = cv2.GC_BGD
    mask[:, -m:] = cv2.GC_BGD
    return mask, (warna_beda or ada_tepi), (median_l, median_a, median_b)


def rapikan(biner):
    """Langkah 4a: buang bercak kecil dan isi lubang. Hanya bagian besar yang dipertahankan."""
    m = cv2.morphologyEx(biner, cv2.MORPH_OPEN, elips(5))
    kontur, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hasil = np.zeros_like(m)
    if kontur:
        luas = [cv2.contourArea(k) for k in kontur]
        pakai = [k for k, l in zip(kontur, luas) if l >= 0.15 * max(luas)]
        cv2.drawContours(hasil, pakai, -1, 255, cv2.FILLED)   # isi lubang
    return hasil


def periksa(mask_foto):
    """Langkah 4b: periksa hasil. Return (berhasil, alasan)."""
    h, w = mask_foto.shape
    porsi = (mask_foto > 0).mean()
    if porsi < 0.03:
        return False, "objek terlalu kecil / tidak ditemukan"
    if porsi > 0.90:
        return False, "objek hampir seluruh gambar (latar ikut terambil)"
    m = max(3, int(0.05 * min(h, w)))
    tepi = np.concatenate([mask_foto[:m].ravel(), mask_foto[-m:].ravel(),
                           mask_foto[:, :m].ravel(), mask_foto[:, -m:].ravel()])
    if (tepi > 0).mean() > 0.5:
        return False, "mask menempel di sebagian besar tepi gambar (latar ikut terambil)"
    kontur, _ = cv2.findContours(mask_foto, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(kontur) > 3:
        return False, "mask terpecah menjadi banyak bagian"
    return True, ""


def segmentasi(img, kotak, kelas):
    """Langkah 1-4. Return mask 640x640 (0/255), status (True/False), alasan."""
    x1, y1, x2, y2 = kotak
    foto = img[y1:y2, x1:x2].copy()                         # hanya area foto, tanpa pita letterbox
    mask_gc, ada_bukti, _ = tebakan_awal(foto, kelas)
    if not ada_bukti:                                       # gambar polos: area tengah yang dipaksa objek tidak boleh dianggap hasil
        return np.zeros(img.shape[:2], np.uint8), False, "tidak ada objek yang terlihat (warna dan tepi sama dengan latar)"
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(foto, mask_gc, None, bgd, fgd, PARAM[kelas]["iterasi"], cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.zeros(img.shape[:2], np.uint8), False, "GrabCut gagal dijalankan"
    biner = np.where((mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    biner = rapikan(biner)
    ok, alasan = periksa(biner)
    mask = np.zeros(img.shape[:2], np.uint8)
    if ok:                                                  # gagal -> mask dikosongkan (ditangani manual di notebook 05)
        mask[y1:y2, x1:x2] = biner
    return mask, ok, alasan


def overlay(img, mask):
    """Warna hijau transparan pada objek dan kontur merah di tepinya."""
    out = img.copy()
    sel = mask > 0
    out[sel] = (0.6 * img[sel] + 0.4 * np.array([0, 220, 0])).astype(np.uint8)
    kontur, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, kontur, -1, (0, 0, 255), max(2, round(min(img.shape[:2]) / 200)))
    return out


def glcm_satu_arah(q, objek, dy, dx):
    """GLCM satu arah. Pasangan dihitung hanya jika kedua piksel berada di dalam mask."""
    h, w = q.shape
    # piksel asal (a) dan piksel tetangga (b) pada jarak (dy, dx)
    a = q[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    b = q[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
    ma = objek[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    mb = objek[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
    sah = ma & mb                                           # pasangan sah: dua-duanya di dalam objek
    pasangan = a[sah].astype(int) * LEVEL + b[sah]
    P = np.bincount(pasangan, minlength=LEVEL * LEVEL).reshape(LEVEL, LEVEL).astype(np.float64)
    P = P + P.T                                             # simetris
    return P / P.sum() if P.sum() > 0 else None             # normalisasi jadi peluang


def fitur_dari_glcm(P):
    """Contrast, homogeneity, energy, entropy dari satu GLCM yang sudah dinormalisasi."""
    i, j = np.indices(P.shape)
    return np.array([(P * (i - j) ** 2).sum(),               # contrast
                     (P / (1 + (i - j) ** 2)).sum(),         # homogeneity
                     np.sqrt((P ** 2).sum()),                # energy (akar dari ASM)
                     -(P[P > 0] * np.log2(P[P > 0])).sum()]) # entropy


def fitur_tekstur(citra_warna, mask):
    """Langkah 2-4: grayscale -> 16 level -> GLCM 4 arah (hanya dalam mask) -> rata-rata fitur."""
    gray = cv2.cvtColor(citra_warna, cv2.COLOR_BGR2GRAY)
    q = (gray // (256 // LEVEL)).astype(np.int64)           # tingkat abu-abu 0 .. 15
    objek = mask > 0
    ys, xs = np.where(objek)                                # potong ke kotak objek agar lebih cepat
    potong = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    q, objek = q[potong], objek[potong]

    hasil = []
    for sudut, (dy, dx) in ARAH.items():
        P = glcm_satu_arah(q, objek, dy * JARAK, dx * JARAK)
        if P is not None:
            hasil.append(fitur_dari_glcm(P))
    if not hasil:
        return None
    rata = np.mean(hasil, axis=0)                           # rata-rata empat arah
    return dict(kontras=rata[0], homogenitas=rata[1], energi=rata[2], entropi=rata[3])


def terapkan_konvolusi(gray, kernel):
    """Menerapkan kernel 3x3 secara eksplisit dengan OpenCV filter2D."""
    return cv2.filter2D(
        gray.astype(np.float32),
        ddepth=cv2.CV_32F,
        kernel=kernel,
        borderType=cv2.BORDER_REFLECT
    )


def normalisasi_tampilan(feature_map):
    """Normalisasi hanya untuk menyimpan/menampilkan feature map."""
    nilai = np.abs(feature_map)
    maksimum = nilai.max()
    if maksimum == 0:
        return np.zeros(nilai.shape, dtype=np.uint8)
    return np.clip(nilai / maksimum * 255, 0, 255).astype(np.uint8)


def hitung_ringkasan(feature_map, mask_objek):
    """Statistik respons konvolusi pada piksel objek saja."""
    nilai = feature_map[mask_objek].astype(np.float64)
    if nilai.size == 0:
        return None
    return {
        "rata_abs": float(np.mean(np.abs(nilai))),
        "std": float(np.std(nilai)),
        "energi": float(np.mean(nilai ** 2))
    }


def proses_konvolusi(citra_warna, mask):
    gray = cv2.cvtColor(citra_warna, cv2.COLOR_BGR2GRAY)
    objek = mask > 0

    sx = terapkan_konvolusi(gray, KERNEL_SOBEL_X)
    sy = terapkan_konvolusi(gray, KERNEL_SOBEL_Y)
    lap = terapkan_konvolusi(gray, KERNEL_LAPLACIAN)

    # Magnitudo gradien gabungan Sobel X dan Sobel Y
    magnitude = np.sqrt(sx ** 2 + sy ** 2)

    # Nolkan respons di luar objek
    for fmap in (sx, sy, lap, magnitude):
        fmap[~objek] = 0

    return gray, {
        "sobel_x": sx,
        "sobel_y": sy,
        "laplacian": lap,
        "gradien_magnitude": magnitude
    }


def simpan_gambar(folder, nama, citra):
    ok, buffer = cv2.imencode(".png", citra)
    if not ok:
        raise OSError(f"Gambar {nama} gagal disimpan.")
    (folder / f"{nama}.png").write_bytes(buffer.tobytes())
    return url_for("uploaded_file", run_id=folder.name, filename=f"{nama}.png")


def proses_foto(citra_asli, kelas, folder):
    lb, kotak = letterbox(citra_asli)
    hasil_gabungan, _, _ = praproses(citra_asli)
    citra_median = median_filter(citra_asli)
    citra_clahe = clahe(citra_asli)

    x1, y1, x2, y2 = kotak
    foto = hasil_gabungan[y1:y2, x1:x2].copy()
    _, _, median_latar = tebakan_awal(foto, kelas)
    mask, ok, alasan = segmentasi(hasil_gabungan, kotak, kelas)
    if not ok:
        raise ValueError(f"Segmentasi tidak berhasil: {alasan}.")
    if not np.any(mask):
        raise ValueError("Segmentasi menghasilkan mask kosong; GLCM dan konvolusi tidak dapat dihitung.")

    citra_objek = cv2.bitwise_and(hasil_gabungan, hasil_gabungan, mask=mask)
    citra_overlay = overlay(hasil_gabungan, mask)
    fitur_glcm = fitur_tekstur(citra_objek, mask)
    if fitur_glcm is None:
        raise ValueError("Tidak ditemukan pasangan piksel valid untuk menghitung GLCM.")

    _, peta_konvolusi = proses_konvolusi(citra_objek, mask)
    konvolusi = []
    rincian_konvolusi = [
        ("sobel_x", "Sobel X", "Tepi dan perubahan intensitas arah horizontal."),
        ("sobel_y", "Sobel Y", "Tepi dan perubahan intensitas arah vertikal."),
        ("gradien_magnitude", "Magnitudo", "Gabungan kekuatan respons Sobel X dan Y."),
        ("laplacian", "Laplacian", "Perubahan intensitas dari kernel Laplacian."),
    ]
    for key, label, deskripsi in rincian_konvolusi:
        ringkasan = hitung_ringkasan(peta_konvolusi[key], mask > 0)
        konvolusi.append({
            "nama": label,
            "deskripsi": deskripsi,
            "gambar": simpan_gambar(folder, key, normalisasi_tampilan(peta_konvolusi[key])),
            "rata_rata": ringkasan["rata_abs"],
        })

    praproses_panels = [
        ("Asli", "Foto yang diunggah.", citra_asli),
        ("Letterbox 640x640", "Foto diposisikan pada kanvas 640 x 640 tanpa mengubah proporsi.", lb),
        ("Median", "Median filter 3x3 pada foto asli, seperti panel contoh notebook.", citra_median),
        ("CLAHE", "CLAHE pada foto asli, seperti panel contoh notebook.", citra_clahe),
        ("Gabungan", "Letterbox, Median, lalu CLAHE; citra yang dipakai untuk segmentasi.", hasil_gabungan),
    ]
    praproses_hasil = [
        {"nama": nama, "deskripsi": deskripsi, "gambar": simpan_gambar(folder, f"praproses_{i}", citra)}
        for i, (nama, deskripsi, citra) in enumerate(praproses_panels)
    ]
    segmentasi_panels = [
        ("Mask", "Mask GrabCut hasil segmentasi.", mask),
        ("Objek", "Citra objek dengan latar di luar mask dibuat hitam.", citra_objek),
        ("Overlay", "Mask objek ditumpuk pada citra gabungan.", citra_overlay),
    ]
    segmentasi_hasil = [
        {"nama": nama, "deskripsi": deskripsi, "gambar": simpan_gambar(folder, f"segmentasi_{i}", citra)}
        for i, (nama, deskripsi, citra) in enumerate(segmentasi_panels)
    ]
    fitur = [
        {"nama": "Kontras", "nilai": float(fitur_glcm["kontras"])},
        {"nama": "Homogenitas", "nilai": float(fitur_glcm["homogenitas"])},
        {"nama": "Energi", "nilai": float(fitur_glcm["energi"])},
        {"nama": "Entropi", "nilai": float(fitur_glcm["entropi"])},
    ]

    return {
        "praproses": praproses_hasil,
        "segmentasi": segmentasi_hasil,
        "median_latar": [
            {"nama": "L", "nilai": float(median_latar[0])},
            {"nama": "A", "nilai": float(median_latar[1])},
            {"nama": "B", "nilai": float(median_latar[2])},
        ],
        "glcm": fitur,
        "konvolusi": konvolusi,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html", kelas_list=KELAS, selected_class="logam")

    kelas = request.form.get("kelas", "")
    unggahan = request.files.get("foto")
    if kelas not in KELAS:
        return render_template(
            "index.html", kelas_list=KELAS, selected_class="logam",
            error="Pilih kelas sampah yang tersedia.",
        ), 400
    if unggahan is None or not unggahan.filename:
        return render_template(
            "index.html", kelas_list=KELAS, selected_class=kelas,
            error="Pilih foto terlebih dahulu.",
        ), 400

    nama_aman = secure_filename(unggahan.filename)
    ekstensi = Path(nama_aman).suffix.lower()
    if ekstensi not in EXTENSIONS:
        return render_template(
            "index.html", kelas_list=KELAS, selected_class=kelas,
            error="Format foto harus JPG, PNG, BMP, atau WEBP.",
        ), 400

    run_id = uuid4().hex
    folder = UPLOAD_DIR / run_id
    folder.mkdir(parents=True, exist_ok=False)
    path_foto = folder / f"foto{ekstensi}"
    unggahan.save(path_foto)
    citra_asli = baca(path_foto)
    if citra_asli is None:
        return render_template(
            "index.html", kelas_list=KELAS, selected_class=kelas,
            error="File tidak dapat dibaca sebagai gambar.",
        ), 400

    try:
        hasil = proses_foto(citra_asli, kelas, folder)
    except (ValueError, OSError, cv2.error) as error:
        return render_template(
            "index.html", kelas_list=KELAS, selected_class=kelas,
            error=str(error),
        ), 422

    hasil["nama_file"] = nama_aman
    hasil["kelas"] = kelas
    return render_template(
        "index.html", kelas_list=KELAS, selected_class=kelas, result=hasil,
    )


@app.route("/uploads/<run_id>/<path:filename>")
def uploaded_file(run_id, filename):
    return send_from_directory(UPLOAD_DIR / run_id, filename)


@app.errorhandler(RequestEntityTooLarge)
def file_terlalu_besar(_error):
    return render_template(
        "index.html", kelas_list=KELAS, selected_class="logam",
        error="Ukuran foto melebihi batas 16 MB.",
    ), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)
