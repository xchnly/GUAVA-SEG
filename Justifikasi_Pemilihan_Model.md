# Justifikasi Pemilihan Model Eksperimen JambuIn

Nov 27, 2026 · @Hendry

## Ringkasan

Saran utamanya: bandingkan model segmentasi dari tiga family, minimal tiga model per family. Family YOLO berisi YOLOv8-Seg, YOLO11-Seg, dan YOLO26-Seg (ukuran n dan s). Family CNN non-YOLO berisi Mask R-CNN, DeepLabV3+ (backbone MobileNetV2), dan U-Net. Family Transformer berisi SegFormer, SegNeXt, dan Mask2Former. Semua model menghasilkan mask piksel, jadi semuanya dibandingkan dengan metrik yang sama (mIoU dan Dice per kelas). Model klasifikasi murni tidak dilatih.

| Family | Model | Jenis segmentasi | Peran | Dukungan utama |
| --- | --- | --- | --- | --- |
| YOLO | YOLOv8n/s-seg | Instance | Baseline paling banyak dipakai di penelitian jambu | GuavaVision AI 2026, Muflih & Prihandono 2026, Zhao dkk. 2025 |
| YOLO | YOLO11n/s-seg | Instance | Generasi penengah | Zhao dkk. 2025, hasil sendiri |
| YOLO | YOLO26n/s-seg | Instance | Kandidat utama model akhir | Jocher dkk. 2026 (arXiv), hasil sendiri |
| CNN | Mask R-CNN (ResNet50-FPN) | Instance | Pembanding dua tahap, preseden di jambu | GuavaVision AI 2026 |
| CNN | DeepLabV3+ (MobileNetV2) | Semantic | CNN ringan untuk HP | Chen dkk. 2025 |
| CNN | U-Net | Semantic | CNN klasik segmentasi | Chen dkk. 2025, Lyu dkk. 2025 |
| Transformer | SegFormer (MiT-B0) | Semantic | Transformer ringan | Chen dkk. 2025 |
| Transformer | SegNeXt (MSCAN-T) | Semantic | Model attention ringan dan cepat | Chen dkk. 2025 |
| Transformer | Mask2Former (Swin-T) | Instance dan semantic | Batas atas akurasi Transformer | Belum ada di koleksi, perlu sumber |
| Tidak inti | Varian m, l, x; YOLOv9, v10, 12; RT-DETR | - | Calon teacher KD atau lampiran | Log KD sendiri, Zhao dkk. 2025 |
| Tidak dilatih | MobileNetV2, EfficientNet-B3, ResNet, ViT (klasifikasi) | - | Dibahas di Bab 2 | Wibowo 2026, Shahade dkk. 2026, Ahmed dkk. 2025 |

## Alasan tiap model

### YOLOv8-Seg: baseline yang paling banyak dipakai

YOLOv8 adalah keluarga YOLO yang paling sering muncul di penelitian jambu dan penyakit tanaman dalam koleksi referensi ini, jadi ia menjadi titik acuan yang wajar.

- GuavaVision AI (2026): pada daun dan buah jambu, YOLOv8-seg mengungguli Mask R-CNN dengan mAP@0.5 segmentasi 0,889 dan mAP@0.5:0.95 0,769. Ini satu-satunya paper di koleksi yang melakukan segmentasi jambu dengan YOLO.
- Muflih & Prihandono (2026): YOLOv8s pada 600 citra penyakit jambu biji mencapai mAP50-95 0,891 dengan waktu inferensi 26,1 ms. Paper ini dari Indonesia dan memakai jambu biji, jadi paling dekat dengan konteks skripsi.
- Rosero dkk. (2026): YOLOv8 digabung SVM berjalan di Raspberry Pi 4 untuk penyakit daun jambu, akurasi 92,5%. Menunjukkan YOLOv8 bisa jalan di perangkat terbatas.
- Zhao dkk. (2025): dari 12 baseline ringan, YOLOv8n punya mAP50 tertinggi di seri n (96,3%) dengan 3,0 juta parameter dan 8,1 GFLOPs, lalu dipangkas dan didistilasi untuk Jetson Nano.
- Li dkk. (2025) dan Singh dkk. (2026) juga membangun model penyakit tanaman di atas YOLOv8 (FPDD-Net dengan KD, dan YOLOv8l-OBB dengan mAP@0.5 sekitar 93%).

### YOLO11-Seg: generasi penengah

YOLO11 dimasukkan supaya perbandingan antargenerasi tidak melompat langsung dari v8 ke 26. Di luar jambu, sudah ada beberapa paper segmentasi buah yang membandingkan YOLO11-seg dengan YOLOv8-seg.

- Zhao dkk. (2025) memasukkan YOLOv11n dan YOLOv11s sebagai baseline. Hasilnya YOLOv11n (91,3% mAP50) justru di bawah YOLOv8n (96,3%) pada dataset jamur akar barley. Ini berguna sebagai argumen bahwa versi lebih baru tidak otomatis lebih baik, jadi tiap generasi perlu diuji di dataset sendiri.
- Muflih & Prihandono (2026) mengutip Arif dkk. (2025), "Analisis Perbandingan Kinerja Model YOLO11 dan YOLOv8 dalam Identifikasi Penyakit pada Daun Tomat" (Bangkit Indonesia, vol. 14 no. 2). Paper Arif belum ada di folder, jadi perlu diunduh dan dibaca dulu sebelum dikutip.

* Sapkota & Karkee (2024), [Comparing YOLOv11 and YOLOv8 for instance segmentation of immature green fruits](https://arxiv.org/abs/2410.19869): pada buah apel muda yang tertutup daun, YOLO11m-seg mendapat mask mAP@50 tertinggi (0,860), tetapi YOLOv8n-seg paling cepat (3,3 ms). Artinya generasi baru tidak selalu menang di semua metrik.
* Hao dkk. (2026), [Instance Segmentation of Yuluxiang Pear Based on Improved YOLOv8n-seg](https://www.mdpi.com/2077-0472/16/3/346), Agriculture 16(3): membandingkan YOLOv5n, YOLOv8n, YOLO11n, dan YOLO12n-seg pada buah pir, model akhir mask mAP50 94,8%.
* Yu dkk. (2026), [OccPepSeg-YOLO for Instance Segmentation of Occluded Peppers](https://mdpi-res.com/d_attachment/agronomy/agronomy-16-01646/article_deploy/agronomy-16-01646.pdf), Agronomy 16: memakai YOLO11n-seg sebagai baseline dan membandingkan YOLOv8n, YOLOv9c, YOLO12n, dan YOLO26n-seg pada cabai.

### YOLO26-Seg: model utama

YOLO26 dipilih sebagai kandidat utama karena rancangannya ditujukan untuk perangkat edge, dan hasil eksperimen sendiri menunjukkan ia paling efisien. Belum ada paper jambu yang memakai YOLO26, tetapi sudah ada paper segmentasi buah lain tahun 2026.

- Jocher dkk. (2026), [Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models](https://arxiv.org/pdf/2606.03748): inferensi end-to-end tanpa NMS, DFL dihapus, pelatihan dengan MuSGD, ProgLoss, dan STAL, serta mendukung segmentasi instance. Melaporkan 40,9 sampai 57,5 mAP COCO pada 1,7 sampai 11,8 ms (T4 TensorRT). Ini paper dari pembuatnya sendiri.
- Sapkota dkk. (2025), [YOLO26: Key Architectural Enhancements and Performance Benchmarking](https://arxiv.org/html/2509.25164v5): ulasan pihak ketiga yang membandingkan YOLO26 dengan YOLOv8 sampai YOLOv13 di Jetson Nano dan Orin.
- Hasil sendiri (log 5-fold): YOLO26s mAP50 0,9711 dan mAP50-95 0,9451, sedangkan YOLO11s 0,9664 dan 0,9332. YOLO26s unggul mAP50-95 di 5 dari 5 fold. YOLO26n (3,1 juta parameter, 0,9669) setara YOLO11s (10,1 juta parameter, 0,9664).
- Alasan teknis yang relevan untuk aplikasi Android: tanpa NMS berarti tidak ada langkah pascaproses tambahan di HP, sehingga konversi ke LiteRT lebih sederhana.

* Sapkota & Karkee (2026), [Optimizing YOLO27, YOLO26, YOLO11, and YOLOv8 for Segmentation in Complex Orchard Environments](https://arxiv.org/pdf/2608.23636): pada bagian buah apel muda, YOLO26s-seg (10,37 juta parameter) mendapat mask mAP50-95 0,397, hampir sama dengan yang terbaik YOLO11s-seg (0,402). Pola ini mirip hasil sendiri: selisih antargenerasi kecil.
* Al Bashir dkk. (2026), [Robotic Strawberry Harvesting with Robust Vision](https://arxiv.org/html/2605.23863): YOLO26-seg dipakai sebagai baseline segmentasi stroberi untuk robot panen, dibandingkan dengan YOLOv8-seg dan YOLO11-seg.
* Dimitrovski dkk. (2026), [Real-Time Fruit Detection on Embedded Edge Hardware](https://arxiv.org/pdf/2609.13551): YOLO26s (deteksi, bukan segmentasi) berjalan 13,4 sampai 15,0 ms per gambar di Jetson Orin Nano pada empat dataset buah. Bukti pendukung untuk perangkat edge.

### Family CNN non-YOLO: Mask R-CNN, DeepLabV3+, U-Net

Tiga model ini mewakili tiga cara CNN melakukan segmentasi: dua tahap per objek (Mask R-CNN), encoder-decoder dengan konvolusi atrous (DeepLabV3+), dan encoder-decoder dengan skip connection (U-Net).

- **Mask R-CNN (ResNet50-FPN), instance.** GuavaVision AI (2026) memakainya sebagai pembanding YOLOv8-seg pada jambu. Sapkota dkk. (2023), [Comparing YOLOv8 and Mask R-CNN for instance segmentation in complex orchard environments](https://arxiv.org/abs/2312.07935v4), terbit di Artificial Intelligence in Agriculture (doi 10.1016/j.aiia.2024.07.001): pada buah apel muda, YOLOv8 presisi 0,93 dan 7,8 ms, sedangkan Mask R-CNN 0,85 dan 12,8 ms. Miao & Li (2026) juga menemukan Mask R-CNN 13,8 poin mAP@0.5 di bawah YOLOv8n-Seg yang dimodifikasi pada tomat ceri.
- **DeepLabV3+ (backbone MobileNetV2), semantic.** Chen dkk. (2025) pada penyakit daun pohon buah: 78,45% mIoU, hanya 5,82 juta parameter, 72 FPS. Goncalves dkk. (2023), [MTLSegFormer](https://arxiv.org/pdf/2305.02813): DeepLabV3+ mengungguli SegFormer pada segmentasi baris tebu (IoU 0,6926 vs 0,6409). Backbone MobileNetV2 juga menyambungkan ke penelitian klasifikasi jambu Wibowo (2026).
- **U-Net, semantic.** Chen dkk. (2025): 82,61% mIoU dengan 24,89 juta parameter, 28 FPS. GuavaVision AI (2026) mengutip Elinisa dkk. yang memakai U-Net untuk penyakit pisang (IoU 93,23). Lyu dkk. (2025) di koleksi juga memakai U-Net sebagai dasar KD segmentasi medis.

Cadangan bila salah satu gagal dijalankan: PSPNet (MobileNet), paling ringan di Chen dkk. (2025) dengan 2,37 juta parameter dan 102 FPS, meski mIoU-nya rendah (68,72%).

### Family Transformer: SegFormer, SegNeXt, Mask2Former

Tiga model ini mewakili Transformer ringan (SegFormer), model attention yang dirancang efisien (SegNeXt), dan Transformer universal yang bisa instance maupun semantic (Mask2Former).

- **SegFormer (MiT-B0), semantic.** Chen dkk. (2025): SegFormer MiT-B3 mendapat 82,53% mIoU dengan 44,64 juta parameter dan 38 FPS. Untuk HP disarankan MiT-B0 yang jauh lebih kecil. Goncalves dkk. (2023) memakai SegFormer sebagai pembanding pada defoliasi kedelai (IoU 0,7898).
- **SegNeXt (MSCAN-T), semantic.** Chen dkk. (2025): 82,87% mIoU, hanya 4,23 juta parameter, 88 FPS, terbaik kedua setelah model usulan mereka. Catatan: SegNeXt memakai attention konvolusional, bukan self-attention murni. Chen dkk. menggolongkannya ke Transformer-based, jadi sebutkan rujukan itu bila memasukkannya ke family ini.
- **Mask2Former (Swin-T atau ResNet50), instance dan semantic.** Miao & Li (2026), [Lightweight MSW-YOLOv8n-Seg](https://public-pages-files-2025.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2025.1731580/pdf), Frontiers in Plant Science 16: pada tomat ceri, Mask2Former hanya 1,4 poin mAP@0.5 di bawah model YOLO usulan, jauh lebih dekat daripada Mask R-CNN. Savvakis dkk. (2026), [Potato Crop Abiotic Stress Detection via Instance Segmentation](https://www.mdpi.com/2673-2688/7/3/111), AI 7(3): Mask2Former Swin-T (47,5 juta parameter) mencapai mAP50 sekitar 0,89 pada daun kentang. Darbyshire dkk. (2023), [Hierarchical Mask2Former](https://arxiv.org/pdf/2310.06582): Mask2Former mengungguli Mask R-CNN pada tanaman bit dan gulma (PQ 69,99 vs 65,79), tetapi hanya 4,9 FPS di T4.

Kesimpulan family Transformer untuk skripsi: Mask2Former berperan sebagai batas atas akurasi, sedangkan SegFormer-B0 dan SegNeXt-T diuji apakah layak untuk HP.

### Kenapa varian m, l, x tidak dimasukkan

Log eksperimen sendiri menunjukkan model besar tidak lebih baik di dataset ini. Pada fold 0, YOLO26x (70,5 juta parameter) mendapat 0,9541 dan YOLO11x 0,9489, di bawah YOLO26n (0,9654). Rata-rata 5-fold juga sama: teacher 0,9601 di bawah YOLO26n 0,9669. Ukurannya juga terlalu besar untuk HP. Varian besar cukup disebut sebagai calon teacher KD.

### Kenapa model klasifikasi tidak dilatih

MobileNetV2, EfficientNet, ResNet, dan ViT hanya memberi satu label per gambar, tidak memberi bentuk dan letak buah. Metriknya (akurasi) juga tidak sebanding dengan mAP mask. Penelitiannya tetap berguna di Bab 2:

- Wibowo (2026): MobileNetV2, 3 kelas buah jambu (Anthracnose, Fruit Fly, Healthy), akurasi 93%.
- Jyothsna & Jain (2026): MobileNetV2 daun jambu, akurasi 90%.
- Shahade dkk. (2026): EfficientNet-B3 2 kelas anthracnose, akurasi 98,5%, 12,3 juta parameter, 13 MB setelah kuantisasi, 214 ms per gambar di Raspberry Pi 4B.
- Ahmed dkk. (2025): ResNet-101 6 kelas, akurasi 98,48%. Verma (2026) dan Shouvo dkk. (2026) juga memakai ResNet50.
- Deepa B G dkk. (2026): ViT 93% dibanding CNN 86% pada 527 citra daun jambu.
- Ugwah & Abolghasemi (2025, file Sharma2025): V2 PlantNet berbasis MobileNet hanya 1,46 MB.

Kalimat kuncinya untuk Bab 2: penelitian jambu terdahulu kebanyakan klasifikasi, sedangkan GuavaVision AI (2026) dan Muflih & Prihandono (2026) menunjukkan perlunya lokalisasi, sehingga skripsi ini memakai segmentasi.

### Kenapa RT-DETR, YOLOv9, YOLOv10, YOLO12 tidak jadi inti

Tiga model per family sudah cukup untuk menjawab pertanyaan penelitian, dan menambah model membuat 5-fold dengan beberapa seed jauh lebih lama. RT-DETR di Ultralytics hanya untuk deteksi, bukan segmentasi. Zhao dkk. (2025) juga menunjukkan model lain tidak unggul jelas di seri ringan: RT-DETR-L butuh 29,4 juta parameter untuk mAP50 deteksi 95,5%, masih di bawah YOLOv8n. Kalau YOLOv9 atau YOLO12 sudah pernah dijalankan, tampilkan di lampiran.

## Kerangka eksperimen

Sembilan arsitektur dari tiga family dilatih pada split yang sama, lalu semua hasilnya diubah ke mask piksel supaya bisa dibandingkan dengan satu metrik. Model terbaik dari sisi akurasi dan kecepatan dikompresi dan diuji di HP.

Masalah yang perlu dijawab sejak awal: YOLO-Seg, Mask R-CNN, dan Mask2Former adalah instance segmentation, sedangkan DeepLabV3+, U-Net, SegFormer, dan SegNeXt adalah semantic segmentation. Solusinya, keluaran model instance digabung menjadi peta kelas per piksel (latar, sehat, rusak), lalu semua model dinilai dengan mIoU dan Dice. mAP mask tetap dilaporkan khusus untuk model instance.

1. Tahap 1, siapkan data: polygon dari Ultralytics diekspor ke dua format, COCO JSON untuk model instance dan PNG mask untuk model semantic. Split 5-fold yang sama dipakai semua model.
2. Tahap 2, latih sembilan arsitektur:
   1. YOLO: YOLOv8, YOLO11, YOLO26, masing-masing n dan s, dengan Ultralytics.
   2. CNN: Mask R-CNN (MMDetection atau Detectron2), DeepLabV3+ MobileNetV2 dan U-Net (MMSegmentation).
   3. Transformer: SegFormer-B0 dan SegNeXt-T (MMSegmentation), Mask2Former Swin-T (MMDetection).
   4. Pengaturan yang disamakan: ukuran input 640, 100 epoch, bobot pretrained, augmentasi hanya di data latih. Learning rate mengikuti bawaan tiap framework dan dicatat di tabel.
3. Tahap 3, pemilihan model: aturan ditulis sebelum melihat hasil. Contoh: pilih model yang mIoU-nya tidak lebih dari 0,01 di bawah model terbaik dan latency HP-nya paling rendah.
4. Tahap 4, kompresi model terpilih: kuantisasi INT8, pruning, dan KD dibandingkan sebagai metode.
5. Tahap 5, uji di HP: ekspor ke ONNX lalu LiteRT, ukur di aplikasi JambuIn. Model yang gagal dikonversi ke LiteRT (kemungkinan Mask2Former) dicatat sebagai temuan, bukan dibuang dari tabel akurasi.

Beban komputasi: 12 konfigurasi (6 YOLO + 6 lainnya) × 5 fold sudah 60 kali pelatihan. Kalau waktu terbatas, ulangan beberapa seed cukup dilakukan pada 3 model terbaik.

| Metrik | Berlaku untuk | Cara ukur |
| --- | --- | --- |
| mIoU (latar, sehat, rusak) | Semua model | Metrik utama bersama, per kelas dan rata-rata |
| Dice per kelas | Semua model | Pelengkap mIoU |
| mAP50 dan mAP50-95 mask | Model instance saja | Data uji tiap fold |
| Precision, recall | Semua model | Per kelas, tingkat piksel atau objek |
| Parameter (juta) | Semua model | Dari ringkasan model |
| GFLOPs | Semua model | Pada input 640 |
| Ukuran file (MB) | Model yang bisa dikonversi | File LiteRT FP32 dan INT8 |
| Latency HP (ms per gambar) | Model yang bisa dikonversi | Median minimal 100 inferensi setelah pemanasan, sebutkan tipe HP |
| Latency GPU (ms per gambar) | Semua model | Sebutkan tipe GPU dan batch 1 |

Catatan statistik: dengan 5 fold, uji Wilcoxon paling kecil bisa memberi p = 0,0625. Jadi tulis "konsisten unggul di 5 dari 5 fold", bukan "signifikan". Variasi antarfold di log (sekitar 0,035) jauh lebih besar dari selisih antarmodel (sekitar 0,005), sehingga hasil 1 fold saja tidak boleh dipakai untuk menyimpulkan.

## Contoh jawaban untuk penguji

**"Kenapa memilih YOLO?"** Karena yang dibutuhkan adalah letak dan bentuk tiap buah, bukan satu label per gambar. Di penelitian jambu, GuavaVision AI (2026) menunjukkan YOLOv8-seg lebih baik dari Mask R-CNN, dan Muflih & Prihandono (2026) mendapat inferensi 26,1 ms dengan YOLOv8s. YOLO satu tahap dan cepat, cocok untuk HP.

**"Kenapa tiga versi YOLO, tidak satu saja?"** Karena versi baru tidak selalu lebih baik di dataset tertentu. Zhao dkk. (2025) menemukan YOLOv11n kalah dari YOLOv8n. Jadi saya bandingkan v8 sebagai baseline yang paling banyak dipakai, v11 sebagai generasi penengah, dan 26 sebagai yang terbaru.

**"Kenapa akhirnya YOLO26?"** Di data saya, YOLO26s unggul mAP50-95 di kelima fold dibanding YOLO11s, dan YOLO26n dengan 3,1 juta parameter setara YOLO11s yang 10,1 juta parameter. Secara desain, YOLO26 tidak memakai NMS sehingga pascaproses di HP lebih sederhana (Jocher dkk., 2026).

**"Kenapa hanya ukuran n dan s?"** Karena targetnya HP. Di data saya, model x dengan 70 juta parameter justru lebih rendah dari model n, jadi model besar tidak memberi keuntungan.

**"Kenapa tidak MobileNetV2 atau EfficientNet, padahal ringan?"** Keduanya model klasifikasi, hanya memberi satu label per gambar. Penelitian seperti Wibowo (2026) dan Shahade dkk. (2026) memang akurat, tetapi tidak menunjukkan buah mana yang rusak bila ada beberapa buah dalam satu foto.

**"Apakah selisihnya signifikan?"** Dengan 5 fold, uji statistik belum bisa memberi p di bawah 0,05, jadi saya menyebutnya konsisten unggul, bukan signifikan. Saya melaporkan rata-rata dan simpangan baku dari semua fold dan seed.

**"Ada penelitian lain yang memakai YOLO26 untuk jambu?"** Sejauh referensi yang saya kumpulkan, belum ada. Itu salah satu celah yang diisi penelitian ini. Sumber YOLO26 yang saya pakai adalah paper Ultralytics di arXiv dan ulasan Sapkota dkk. (2025).

**"Kenapa membandingkan tiga family?"** Supaya pilihan YOLO tidak hanya karena kebiasaan. CNN klasik seperti DeepLabV3+ dan U-Net, serta Transformer seperti SegFormer dan Mask2Former, sama-sama banyak dipakai untuk segmentasi tanaman (Chen dkk., 2025; Miao & Li, 2026). Kalau YOLO tetap unggul setelah diadu dengan mereka di data yang sama, alasannya lebih kuat.

**"YOLO itu instance, DeepLabV3+ semantic. Adil tidak dibandingkan?"** Saya ubah semua keluaran menjadi peta kelas per piksel, lalu menilai semuanya dengan mIoU dan Dice. mAP hanya saya bandingkan antar model instance.

**"Transformer biasanya lebih akurat, kenapa tidak dipakai?"** Di penelitian terdahulu selisihnya kecil. Miao & Li (2026) mendapati Mask2Former hanya 1,4 poin di bawah YOLO ringan pada tomat ceri, sedangkan Darbyshire dkk. (2023) mencatat Mask2Former hanya sekitar 5 FPS di GPU T4. Untuk aplikasi HP, kecepatan dan kemudahan konversi ikut menentukan. Jawaban akhirnya tetap mengikuti hasil di data saya.

## Catatan kejujuran

Beberapa klaim di atas belum punya dukungan paper yang kuat, jadi perlu hati-hati saat menulis.

- YOLO26 tidak ada di 33 PDF koleksi. Sumbernya hanya arXiv (Jocher dkk. 2026 dari Ultralytics, Sapkota dkk. 2025, dan Chakrabarty 2026, [YOLO26: An Analysis of NMS-Free End to End Framework](https://arxiv.org/html/2601.12882v2)), belum ditelaah sejawat. Angka "43% lebih cepat di CPU" berasal dari isi paper dan klaim Ultralytics, bukan uji independen di HP.
- YOLO11 hanya muncul sebagai baseline di Zhao dkk. (2025) dan di daftar pustaka Muflih & Prihandono (2026). Belum ada paper jambu yang memakai YOLO11.
- Zhao dkk. (2025) adalah deteksi jamur akar barley, bukan segmentasi jambu. Pakai sebagai bukti umum, bukan bukti untuk jambu.
- File "29\_Sharma2025" ternyata ditulis Ugwah & Abolghasemi (2025) di Scientific Reports. Nama penulis di daftar pustaka harus mengikuti paper.
- Klaim "tanpa NMS membuat aplikasi lebih cepat" perlu dibuktikan dengan latency hasil ukur sendiri di HP.
- Perlu dicek: ruang lingkup poin 3 masih menulis segmentasi tiap buah sebagai objek tersendiri (instance), sedangkan catatan Oktober menyebut pindah ke semantic segmentation. Metrik mAP mask di dokumen ini mengikuti YOLO-Seg (instance). Kalau memang semantic, metrik utamanya sebaiknya mIoU.

Catatan tambahan setelah family CNN dan Transformer dimasukkan:

- Angka Chen dkk. (2025) untuk DeepLabV3+, U-Net, SegFormer, dan SegNeXt berasal dari segmentasi lesi daun, bukan buah. Pakai sebagai gambaran umum, bukan target angka.
- Beberapa paper dari luar koleksi baru dibaca abstrak dan sebagian isinya (Hao 2026, Yu 2026, Al Bashir 2026, Savvakis 2026, Miao & Li 2026). Unduh PDF lengkapnya dan cek angka sebelum dikutip di Bab 2.
- Banyak yang masih arXiv (Sapkota 2024 dan 2026, Al Bashir 2026, Dimitrovski 2026, Darbyshire 2023, Goncalves 2023), belum ditelaah sejawat. Yang sudah terbit di jurnal: Sapkota 2023 (AIIA 2024), Miao & Li (Frontiers 2026), Hao (Agriculture 2026), Yu (Agronomy 2026), Savvakis (AI 2026).
- Paper asli SegFormer terbit 2021, di bawah batas tahun 2022. Kutip pemakaiannya lewat Chen dkk. (2025) atau Goncalves dkk. (2023), bukan paper aslinya, kecuali dosen membolehkan.
- Paper Mask2Former yang khusus buah hanya Miao & Li (2026) pada tomat ceri. Mask2Former tidak dijamin bisa dikonversi ke LiteRT, jadi kemungkinan hanya diukur di GPU.

## Sumber

PDF di folder knowledge proyek: no. 1, 3, 7, 8, 14, 15, 18, 20, 21, 23, 24, 25, 29, 33, serta catatan log-eksperimen-kd.md dan ruang-lingkup.md. Sumber daring:

- [Jocher dkk. 2026, Ultralytics YOLO26 (arXiv 2606.03748)](https://arxiv.org/pdf/2606.03748)
- [Sapkota dkk. 2025, YOLO26 Key Architectural Enhancements (arXiv 2509.25164)](https://arxiv.org/html/2509.25164v5)
- [Chakrabarty 2026, YOLO26 NMS-Free Analysis (arXiv 2601.12882)](https://arxiv.org/html/2601.12882v2)

Sumber segmentasi dari buah dan bidang lain:

- [Sapkota & Karkee 2024, YOLOv11 vs YOLOv8 untuk buah apel muda (arXiv 2410.19869)](https://arxiv.org/abs/2410.19869)
- [Sapkota & Karkee 2026, YOLO27/26/11/v8 di kebun apel (arXiv 2608.23636)](https://arxiv.org/pdf/2608.23636)
- [Al Bashir dkk. 2026, segmentasi stroberi dengan YOLO26-seg (arXiv 2605.23863)](https://arxiv.org/html/2605.23863)
- [Dimitrovski dkk. 2026, YOLO26s di Jetson Orin Nano (arXiv 2609.13551)](https://arxiv.org/pdf/2609.13551)
- [Hao dkk. 2026, segmentasi pir YOLOv8n-seg (Agriculture 16(3):346)](https://www.mdpi.com/2077-0472/16/3/346)
- [Yu dkk. 2026, OccPepSeg-YOLO cabai (Agronomy 16:1646)](https://mdpi-res.com/d_attachment/agronomy/agronomy-16-01646/article_deploy/agronomy-16-01646.pdf)
- [Miao & Li 2026, MSW-YOLOv8n-Seg tomat ceri vs Mask R-CNN dan Mask2Former (Frontiers in Plant Science 16:1731580)](https://public-pages-files-2025.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2025.1731580/pdf)
- [Sapkota dkk. 2023, YOLOv8 vs Mask R-CNN di kebun apel (arXiv 2312.07935)](https://arxiv.org/abs/2312.07935v4)
- [Savvakis dkk. 2026, Mask2Former daun kentang (AI 7(3):111)](https://www.mdpi.com/2673-2688/7/3/111)
- [Darbyshire dkk. 2023, Hierarchical Mask2Former (arXiv 2310.06582)](https://arxiv.org/pdf/2310.06582)
- [Goncalves dkk. 2023, MTLSegFormer vs SegFormer dan DeepLabV3+ (arXiv 2305.02813)](https://arxiv.org/pdf/2305.02813)
- Chen dkk. 2025, Disease-Seg (PDF no. 28 di folder): tabel pembanding DeepLabV3+, U-Net, PSPNet, HRNetV2, SegFormer, SegNeXt
