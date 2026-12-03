WASTIFY - WEB DEMO PENGOLAHAN CITRA LOKAL

Demo ini berjalan lokal di komputer sendiri, pada 127.0.0.1:5001.
Tidak mengirim foto ke internet dan tidak mengubah notebook atau Flask lama.

LANGKAH 1 - SIAPKAN PYTHON
Pastikan Python 3.10 atau lebih baru sudah terpasang.
Buka PowerShell, lalu masuk ke folder web_demo_wastify:

  cd "D:\proyek akhir\pcv dan sistem cerdas\Wastify_cerdas_pcv\web_demo_wastify"

LANGKAH 2 - PASANG KEBUTUHAN
Jalankan perintah berikut satu per satu:

  py -m venv .venv
  .venv\Scripts\activate
  python -m pip install -r requirements.txt

LANGKAH 3 - JALANKAN DAN BUKA DI BROWSER
Di PowerShell yang sama, jalankan:

  python app.py

Biarkan jendela PowerShell tetap terbuka. Buka Google Chrome, lalu kunjungi:

  http://127.0.0.1:5001

Pilih kelas sampah yang sesuai, pilih foto, lalu klik "Proses foto".
Foto dan gambar hasil disimpan di folder uploads lokal.
Untuk menghentikan aplikasi, tekan Ctrl+C di PowerShell.

KIRIM DEMO KE TEMAN DALAM ZIP
Tutup aplikasi. Dari folder induk Wastify_cerdas_pcv di PowerShell,
buat ZIP dengan perintah:

  Compress-Archive -Path .\web_demo_wastify -DestinationPath .\web_demo_wastify.zip -Force

Kirim file web_demo_wastify.zip. Teman mengekstraknya, membuka folder
web_demo_wastify, lalu mengikuti LANGKAH 1 sampai LANGKAH 3 di atas.
Folder .venv tidak perlu ikut dikirim; setiap komputer memasang kebutuhannya
sendiri dengan requirements.txt.
