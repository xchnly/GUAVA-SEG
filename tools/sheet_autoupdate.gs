/**
 * JambuIn – update otomatis Training Plan (Google Sheets) dari folder hasil di Google Drive.
 *
 * Cara pasang (sekali):
 *   1. Buka spreadsheet → Extensions (Ekstensi) → Apps Script.
 *   2. Hapus isi Code.gs, tempel SELURUH file ini, klik Save (ikon disket).
 *   3. Pilih fungsi `aktifkanOtomatis` di toolbar → Run → izinkan akses (Review permissions →
 *      pilih akun → Advanced → Go to ... (unsafe) → Allow). Ini aman: script milikmu sendiri.
 *   4. Selesai. Sheet diperbarui tiap 10 menit, juga ada menu "JambuIn" di spreadsheet.
 *
 * Yang dibaca: <ROOT>/results/<model>/<dataset>/s<seed>_f<fold>.json  -> Status "Selesai" + mIoU + mAP50 +
 *              mAP50-95 (model instance; kolom mAP ditambahkan otomatis bila belum ada) + tanggal
 *              ... .error.txt -> "Error";  ... .lock (Colab sedang melatih) -> "Jalan"
 * Kolom dicari dari judul di baris 1, jadi boleh menambah/menghapus kolom lain.
 */
const CONFIG = {
  ROOT: 'JambuIn_Benchmark', // path folder di My Drive, mis. 'Skripsi/JambuIn_Benchmark'
  ROOT_ID: '',               // opsional: ID folder (bagian akhir URL folder Drive). Diisi = ROOT diabaikan.
  SHEET: 'Rencana',
  MENIT: 10,                 // interval update otomatis: 1, 5, 10, 15, atau 30
  MAKS_BACA_JSON: 400,       // batas file JSON yang dibaca per update (agar tidak melewati batas 6 menit)
};

function onOpen() {
  SpreadsheetApp.getUi().createMenu('JambuIn')
    .addItem('Update sekarang', 'updateDariDrive')
    .addItem('Aktifkan update otomatis', 'aktifkanOtomatis')
    .addItem('Matikan update otomatis', 'matikanOtomatis')
    .addToUi();
}

function aktifkanOtomatis() {
  matikanOtomatis();
  ScriptApp.newTrigger('updateDariDrive').timeBased().everyMinutes(CONFIG.MENIT).create();
  updateDariDrive();
  try {
    SpreadsheetApp.getActive().toast('Update otomatis aktif (tiap ' + CONFIG.MENIT + ' menit).', 'JambuIn', 8);
  } catch (e) {}
}

function matikanOtomatis() {
  ScriptApp.getProjectTriggers()
    .filter(t => t.getHandlerFunction() === 'updateDariDrive')
    .forEach(t => ScriptApp.deleteTrigger(t));
}

function folderRoot_() {
  if (CONFIG.ROOT_ID) return DriveApp.getFolderById(CONFIG.ROOT_ID);
  let f = DriveApp.getRootFolder();
  for (const part of CONFIG.ROOT.split('/').filter(String)) {
    const it = f.getFoldersByName(part);
    if (!it.hasNext()) throw new Error('Folder "' + CONFIG.ROOT + '" tidak ditemukan di My Drive. Ubah CONFIG.ROOT / ROOT_ID.');
    f = it.next();
  }
  return f;
}

function indeksFile_(results) {
  const files = {};
  const models = results.getFolders();
  while (models.hasNext()) {
    const m = models.next();
    const dss = m.getFolders();
    while (dss.hasNext()) {
      const d = dss.next();
      const fs = d.getFiles();
      while (fs.hasNext()) {
        const f = fs.next();
        files[m.getName() + '/' + d.getName() + '/' + f.getName()] = f;
      }
    }
  }
  return files;
}

function updateDariDrive() {
  const lock = LockService.getScriptLock();
  if (!lock.tryLock(5000)) return;
  try {
    const ss = SpreadsheetApp.getActive();
    const sh = ss.getSheetByName(CONFIG.SHEET);
    if (!sh) throw new Error('Sheet "' + CONFIG.SHEET + '" tidak ada.');
    const lastRow = sh.getLastRow();
    if (lastRow < 2) return;
    const norm = h => String(h).trim().toLowerCase().replace(/[\s_\-.]/g, '');
    let header = sh.getRange(1, 1, 1, sh.getLastColumn()).getValues()[0].map(norm);
    // Kolom mAP otomatis ditambahkan di ujung kanan tabel bila belum ada (kolom lain tidak bergeser)
    const nHead = header.filter(h => h !== '').length;
    const tambah = [['map50', 'mAP50'], ['map5095', 'mAP50-95']].filter(([k]) => !header.includes(k));
    if (tambah.length) {
      const src = sh.getRange(1, header.findIndex(h => h === 'miou') + 1 || nHead);
      tambah.forEach(([, judul], i) => {
        const cell = sh.getRange(1, nHead + 1 + i);
        src.copyTo(cell, SpreadsheetApp.CopyPasteType.PASTE_FORMAT, false);
        cell.setValue(judul);
      });
      header = sh.getRange(1, 1, 1, sh.getLastColumn()).getValues()[0].map(norm);
    }
    const lastCol = header.length;
    const col = name => header.findIndex(h => h.startsWith(name));
    const exact = name => header.indexOf(name);
    const c = {
      key: col('modelkey'), ds: col('dataset'), seed: col('seed'), fold: col('fold'),
      status: col('status'), tgl: col('tanggal'), miou: exact('miou'), plat: col('platform'), cat: col('catatan'),
      map50: exact('map50'), map5095: exact('map5095'),
    };
    ['key', 'ds', 'seed', 'fold', 'status'].forEach(k => {
      if (c[k] < 0) throw new Error('Kolom "' + k + '" tidak ditemukan di baris judul sheet ' + CONFIG.SHEET);
    });

    const results = folderRoot_().getFoldersByName('results');
    if (!results.hasNext()) throw new Error('Folder results/ belum ada di ' + CONFIG.ROOT);
    const files = indeksFile_(results.next());

    const data = sh.getRange(2, 1, lastRow - 1, lastCol).getValues();
    // hanya kolom yang diisi script yang ditulis balik (kolom lain & rumus tidak disentuh)
    const outCols = [c.status, c.tgl, c.miou, c.map50, c.map5095, c.plat, c.cat].filter(i => i >= 0);
    const r4 = v => Math.round(v * 1e4) / 1e4;
    const before = data.map(r => outCols.map(i => r[i]).join('\u0001'));
    let nBaca = 0;

    data.forEach(r => {
      if (r[c.key] === '' || r[c.ds] === '') return;
      const base = r[c.key] + '/' + r[c.ds] + '/s' + r[c.seed] + '_f' + r[c.fold];
      const js = files[base + '.json'], er = files[base + '.error.txt'], lk = files[base + '.lock'];
      if (js) {
        r[c.status] = 'Selesai';
        const perluBaca = [c.miou, c.map50, c.map5095, c.tgl, c.plat].some(i => i >= 0 && r[i] === '');
        if (perluBaca && nBaca < CONFIG.MAKS_BACA_JSON) {
          nBaca++;
          try {
            const j = JSON.parse(js.getBlob().getDataAsString());
            const m = (j.metrics || {})[j.train_ds] || {};
            if (c.miou >= 0 && r[c.miou] === '' && typeof m.mIoU === 'number') r[c.miou] = r4(m.mIoU);
            // mAP hanya ada untuk model instance (YOLO, Mask R-CNN, Mask2Former); model semantic diberi '-'
            const inst = typeof m.mAP50_95 === 'number';
            if (c.map50 >= 0 && r[c.map50] === '') r[c.map50] = inst && typeof m.mAP50 === 'number' ? r4(m.mAP50) : '-';
            if (c.map5095 >= 0 && r[c.map5095] === '') r[c.map5095] = inst ? r4(m.mAP50_95) : '-';
            if (c.tgl >= 0 && r[c.tgl] === '') r[c.tgl] = j.finished ? String(j.finished).slice(0, 16) : js.getLastUpdated();
            if (c.plat >= 0 && r[c.plat] === '' && j.env && j.env.gpu) r[c.plat] = j.env.gpu;
          } catch (e) {
            if (c.tgl >= 0 && r[c.tgl] === '') r[c.tgl] = js.getLastUpdated();
          }
        }
      } else if (er) {
        r[c.status] = 'Error';
        if (c.cat >= 0 && r[c.cat] === '') r[c.cat] = 'lihat ' + base + '.error.txt';
      } else if (lk) {
        r[c.status] = 'Jalan';
      } else if (r[c.status] === 'Jalan') {
        r[c.status] = 'Belum';  // kunci hilang tanpa hasil: sesi terputus
      }
      // Status "Selesai" yang dicentang manual (mis. hasil Kaggle belum diimpor) tidak diubah.
    });

    // tulis per kolom, hanya bila ada perubahan
    let berubah = 0;
    data.forEach((r, i) => { if (outCols.map(k => r[k]).join('\u0001') !== before[i]) berubah++; });
    if (berubah) {
      outCols.forEach(ci => sh.getRange(2, ci + 1, data.length, 1).setValues(data.map(r => [r[ci]])));
    }
    sh.getRange(1, c.status + 1).setNote('Update otomatis terakhir: ' +
      Utilities.formatDate(new Date(), ss.getSpreadsheetTimeZone(), 'yyyy-MM-dd HH:mm') +
      ' (' + berubah + ' baris berubah)');
  } finally {
    lock.releaseLock();
  }
}
