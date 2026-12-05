from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.formatting.rule import CellIsRule, FormulaRule
from openpyxl.utils import get_column_letter as L
from openpyxl.comments import Comment

F = "Arial"
def font(**k): return Font(name=F, size=k.pop("size", 10), **k)
HDR = PatternFill("solid", fgColor="1F4E78"); YEL = PatternFill("solid", fgColor="FFF2CC")
GRY = PatternFill("solid", fgColor="F2F2F2")
thin = Side(style="thin", color="BFBFBF"); B = Border(left=thin, right=thin, top=thin, bottom=thin)
GREEN = PatternFill("solid", fgColor="C6EFCE"); AMBER = PatternFill("solid", fgColor="FFEB9C"); RED = PatternFill("solid", fgColor="FFC7CE")

MODELS = [  # notebook, family, label, key, est menit/run T4
 ("01","YOLO","YOLOv8n-seg","yolov8n",8),("01","YOLO","YOLOv8s-seg","yolov8s",12),
 ("02","YOLO","YOLO11n-seg","yolo11n",8),("02","YOLO","YOLO11s-seg","yolo11s",12),
 ("03","YOLO","YOLO26n-seg","yolo26n",8),("03","YOLO","YOLO26s-seg","yolo26s",12),
 ("04","CNN","Mask R-CNN R50-FPN","maskrcnn_r50",25),("05","CNN","DeepLabV3+ MobileNetV2","deeplabv3p_mnv2",9),
 ("06","CNN","U-Net ResNet34","unet_r34",12),("07","Transformer","SegFormer MiT-B0","segformer_b0",9),
 ("08","Transformer","SegNeXt MSCAN-T","segnext_t",9),("09","Transformer","Mask2Former Swin-T","mask2former_swint",40)]
DS = ["primer","sekunder","gabungan"]; SEEDS=[10,20,30,40,50]; FOLDS=[0,1,2,3,4]
STATUS = ["Belum","Jalan","Selesai","Error"]

wb = Workbook()
# ---------------- Petunjuk
ws = wb.active; ws.title = "Petunjuk"
rows = [
 ("Training Plan JambuIn Benchmark", "title"),
 ("12 konfigurasi model × 3 dataset × 5 seed × 5 fold = 900 run. Satu baris di sheet 'Rencana' = satu run = satu file results/<model>/<dataset>/s<seed>_f<fold>.json.", None),
 ("", None),
 ("Cara mengisi", "h"),
 ("1. Buka sheet 'Rencana'. Isi HANYA kolom berwarna kuning: Status, Platform/Akun, Tanggal selesai, mIoU, Catatan.", None),
 ("2. Status dipilih dari daftar: Belum · Jalan · Selesai · Error. Warna baris ikut berubah.", None),
 ("3. Pakai tombol filter di judul kolom untuk melihat satu model/seed/dataset saja (mis. Tahap = A).", None),
 ("4. Cocokkan dengan Drive: run selesai bila file .json-nya ada di results/<model key>/<dataset>/ (kolom 'File hasil').", None),
 ("5. Sheet 'Ringkasan' dan 'Peta' terisi otomatis dari kolom Status. Jangan diketik manual.", None),
 ("6. Kolom 'Estimasi menit/run' di 'Ringkasan' (teks biru) boleh diganti dengan rata-rata menit/run nyata dari log notebook.", None),
 ("", None),
 ("Tahap", "h"),
 ("A = seed 10 untuk semua model (hasil 5-fold lengkap tiap model). Kerjakan dulu.", None),
 ("B = seed 20, 30, 40, 50. Bila waktu terbatas, cukup untuk 3 model terbaik hasil tahap A.", None),
 ("", None),
 ("Contoh baris yang sudah diisi", "h"),
]
for i,(t,k) in enumerate(rows,1):
    c = ws.cell(i,1,t)
    c.font = font(size=14,bold=True) if k=="title" else font(bold=True,size=11) if k=="h" else font()
ex_hdr = ["No","Tahap","Notebook","Model","Dataset","Seed","Fold","Status","Platform/Akun","Tanggal selesai","mIoU","Catatan"]
ex_val = [1,"A","03","YOLO26n-seg","primer",10,0,"Selesai","Colab A100","2026-12-06",0.9123,"9 mnt/run"]
r0 = len(rows)+1
for j,(h,v) in enumerate(zip(ex_hdr,ex_val),1):
    a = ws.cell(r0,j,h); a.font=font(bold=True,color="FFFFFF"); a.fill=HDR; a.border=B
    b = ws.cell(r0+1,j,v); b.font=font(); b.border=B
    if j>=8: b.fill=GREEN if j==8 else YEL
ws.cell(r0+1,11).number_format="0.0000"
ws.cell(r0+3,1,"Catatan: nilai mIoU di atas hanya contoh format, bukan hasil sebenarnya.").font=font(italic=True,color="808080")
ws.column_dimensions["A"].width=6
for j,w in enumerate([6,7,10,22,11,7,6,10,15,15,9,14],1): ws.column_dimensions[L(j)].width=max(w, ws.column_dimensions[L(j)].width or 0)
ws.column_dimensions["A"].width=8

# ---------------- Rencana
wr = wb.create_sheet("Rencana")
hdr = ["No","Tahap","Notebook (Colab / Kaggle)","Family","Model","Model key","Dataset","Seed","Fold","File hasil",
       "Status","Platform/Akun","Tanggal selesai","mIoU","Catatan"]
widths = [6,7,24,12,22,18,11,7,6,40,10,16,15,9,30]
for j,(h,w) in enumerate(zip(hdr,widths),1):
    c = wr.cell(1,j,h); c.font=font(bold=True,color="FFFFFF"); c.fill=HDR; c.alignment=Alignment(horizontal="center",vertical="center",wrap_text=True); c.border=B
    wr.column_dimensions[L(j)].width=w
wr.row_dimensions[1].height=30
n=0
NBNAME = {"01":"01_yolov8_seg","02":"02_yolo11_seg","03":"03_yolo26_seg","04":"04_mask_rcnn","05":"05_deeplabv3plus",
          "06":"06_unet","07":"07_segformer","08":"08_segnext","09":"09_mask2former"}
for nb,fam,lab,key,est in MODELS:
    for s in SEEDS:
        for d in DS:
            for f in FOLDS:
                n+=1; r=n+1
                vals=[n,"A" if s==10 else "B",f"{NBNAME[nb]} / K{nb}",fam,lab,key,d,s,f,f"results/{key}/{d}/s{s}_f{f}.json","Belum",None,None,None,None]
                for j,v in enumerate(vals,1):
                    c=wr.cell(r,j,v); c.font=font(); c.border=B
                    if j>=11: c.fill=YEL
                wr.cell(r,13).number_format="yyyy-mm-dd"; wr.cell(r,14).number_format="0.0000"
last = n+1
dv = DataValidation(type="list", formula1='"'+",".join(STATUS)+'"', allow_blank=True); dv.add(f"K2:K{last}"); wr.add_data_validation(dv)
dvp = DataValidation(type="list", formula1='"Colab A100,Colab akun 2,Colab akun 3,Kaggle akun 1,Kaggle akun 2"', allow_blank=True, showErrorMessage=False)
dvp.add(f"L2:L{last}"); wr.add_data_validation(dvp)
dvd = DataValidation(type="date", operator="greaterThan", formula1="DATE(2026,1,1)", allow_blank=True); dvd.add(f"M2:M{last}"); wr.add_data_validation(dvd)
rng=f"A2:O{last}"
wr.conditional_formatting.add(rng, FormulaRule(formula=['$K2="Selesai"'], fill=GREEN))
wr.conditional_formatting.add(rng, FormulaRule(formula=['$K2="Jalan"'], fill=AMBER))
wr.conditional_formatting.add(rng, FormulaRule(formula=['$K2="Error"'], fill=RED))
wr.auto_filter.ref=f"A1:O{last}"; wr.freeze_panes="K2"
wr["K1"].comment = Comment("Pilih dari daftar: Belum / Jalan / Selesai / Error", "plan")
wr["N1"].comment = Comment("Opsional: mIoU in-domain dari pesan 'OK ... mIoU=' di log notebook", "plan")

# ---------------- Ringkasan
wsum = wb.create_sheet("Ringkasan")
R = "Rencana"
wsum["A1"]="Ringkasan progres"; wsum["A1"].font=font(size=14,bold=True)
# overall
lab=[("Total run","=COUNTA(Rencana!A2:A%d)"%last),
     ("Selesai",f'=COUNTIF({R}!K2:K{last},"Selesai")'),
     ("Sedang jalan",f'=COUNTIF({R}!K2:K{last},"Jalan")'),
     ("Error",f'=COUNTIF({R}!K2:K{last},"Error")'),
     ("Progres total","=IF(B3=0,0,B4/B3)"),
     ("Tahap A selesai (seed 10)",f'=COUNTIFS({R}!B2:B{last},"A",{R}!K2:K{last},"Selesai")'),
     ("Tahap A total",f'=COUNTIF({R}!B2:B{last},"A")'),
     ("Progres tahap A","=IF(B9=0,0,B8/B9)"),
     ("Sisa estimasi jam GPU (T4)","=SUM(K16:K27)")]
for i,(a,f) in enumerate(lab,3):
    wsum.cell(i,1,a).font=font(bold=True); c=wsum.cell(i,2,f); c.font=font(); c.border=B
    if "Progres" in a: c.number_format="0.0%"
    elif "jam" in a: c.number_format="0.0"
    else: c.number_format="0"
# per model table
h=["Notebook","Model","Model key","primer (dari 25)","sekunder (dari 25)","gabungan (dari 25)","Selesai (dari 75)","Progres","Seed 10 (dari 15)","Estimasi menit/run (T4)","Sisa jam (perkiraan)"]
hr=15
for j,t in enumerate(h,1):
    c=wsum.cell(hr,j,t); c.font=font(bold=True,color="FFFFFF"); c.fill=HDR; c.alignment=Alignment(wrap_text=True,horizontal="center",vertical="center"); c.border=B
wsum.row_dimensions[hr].height=32
for i,(nb,fam,lab_,key,est) in enumerate(MODELS):
    r=hr+1+i
    wsum.cell(r,1,nb); wsum.cell(r,2,lab_); wsum.cell(r,3,key)
    for k,d in enumerate(DS):
        wsum.cell(r,4+k,f'=COUNTIFS({R}!$F$2:$F${last},$C{r},{R}!$G$2:$G${last},"{d}",{R}!$K$2:$K${last},"Selesai")')
    wsum.cell(r,7,f"=SUM(D{r}:F{r})")
    wsum.cell(r,8,f"=G{r}/75").number_format="0%"
    wsum.cell(r,9,f'=COUNTIFS({R}!$F$2:$F${last},$C{r},{R}!$H$2:$H${last},10,{R}!$K$2:$K${last},"Selesai")')
    c=wsum.cell(r,10,est); c.font=font(color="0000FF"); c.fill=YEL
    wsum.cell(r,11,f"=(75-G{r})*J{r}/60").number_format="0.0"
    for j in range(1,12):
        c=wsum.cell(r,j); c.border=B
        if j!=10: c.font=font()
tr=hr+1+len(MODELS)
wsum.cell(tr,2,"Total").font=font(bold=True)
for j,col in [(4,"D"),(5,"E"),(6,"F"),(7,"G"),(9,"I"),(11,"K")]:
    c=wsum.cell(tr,j,f"=SUM({col}{hr+1}:{col}{tr-1})"); c.font=font(bold=True); c.border=B
    if j==11: c.number_format="0.0"
c=wsum.cell(tr,8,f"=G{tr}/900"); c.number_format="0%"; c.font=font(bold=True); c.border=B
wsum.cell(tr+2,1,"Estimasi menit/run (biru) adalah perkiraan kasar untuk GPU T4 dari README, bukan hasil ukur. Ganti dengan rata-rata nyata dari log ('rata-rata X mnt/run'). A100 kira-kira 3-5x lebih cepat.").font=font(italic=True,color="808080")
# per seed
sr=tr+4
wsum.cell(sr,1,"Progres per seed").font=font(bold=True,size=11)
for j,t in enumerate(["Seed","Selesai","Total","Progres"],1):
    c=wsum.cell(sr+1,j,t); c.font=font(bold=True,color="FFFFFF"); c.fill=HDR; c.border=B
for i,s in enumerate(SEEDS):
    r=sr+2+i
    wsum.cell(r,1,s); wsum.cell(r,2,f'=COUNTIFS({R}!$H$2:$H${last},A{r},{R}!$K$2:$K${last},"Selesai")')
    wsum.cell(r,3,f"=COUNTIF({R}!$H$2:$H${last},A{r})"); c=wsum.cell(r,4,f"=IF(C{r}=0,0,B{r}/C{r})"); c.number_format="0%"
    for j in range(1,5): wsum.cell(r,j).font=font(); wsum.cell(r,j).border=B
for col,w in zip("ABCDEFGHIJK",[26,24,18,11,11,11,11,9,11,13,12]): wsum.column_dimensions[col].width=w
wsum.conditional_formatting.add(f"H{hr+1}:H{tr}", CellIsRule(operator="greaterThanOrEqual", formula=["1"], fill=GREEN))

# ---------------- Peta (grid)
wp = wb.create_sheet("Peta")
wp["A1"]="Peta run: ✓ selesai · … jalan · ✗ error · kosong = belum"; wp["A1"].font=font(size=12,bold=True)
wp.cell(3,1,"Model").font=font(bold=True,color="FFFFFF"); wp.cell(3,2,"Model key").font=font(bold=True,color="FFFFFF"); wp.cell(3,3,"Dataset").font=font(bold=True,color="FFFFFF")
for j in range(1,4): wp.cell(3,j).fill=HDR; wp.cell(3,j).border=B
col=4
for s in SEEDS:
    wp.cell(2,col,f"seed {s}").font=font(bold=True); wp.merge_cells(start_row=2,start_column=col,end_row=2,end_column=col+4)
    wp.cell(2,col).alignment=Alignment(horizontal="center")
    for f in FOLDS:
        c=wp.cell(3,col,f"f{f}"); c.font=font(bold=True,color="FFFFFF"); c.fill=HDR; c.border=B; c.alignment=Alignment(horizontal="center")
        wp.column_dimensions[L(col)].width=4.5; col+=1
r=4
for nb,fam,lab_,key,est in MODELS:
    for d in DS:
        wp.cell(r,1,lab_).font=font(); wp.cell(r,2,key).font=font(); wp.cell(r,3,d).font=font()
        for j in range(1,4): wp.cell(r,j).border=B
        col=4
        for s in SEEDS:
            for f in FOLDS:
                base=f'{R}!$F$2:$F${last},$B{r},{R}!$G$2:$G${last},$C{r},{R}!$H$2:$H${last},{s},{R}!$I$2:$I${last},{f},{R}!$K$2:$K${last}'
                c=wp.cell(r,col,f'=IF(COUNTIFS({base},"Selesai")>0,"✓",IF(COUNTIFS({base},"Jalan")>0,"…",IF(COUNTIFS({base},"Error")>0,"✗","")))')
                c.font=font(); c.alignment=Alignment(horizontal="center"); c.border=B; col+=1
        r+=1
grid=f"D4:{L(28)}{r-1}"
wp.conditional_formatting.add(grid, CellIsRule(operator="equal", formula=['"✓"'], fill=GREEN))
wp.conditional_formatting.add(grid, CellIsRule(operator="equal", formula=['"…"'], fill=AMBER))
wp.conditional_formatting.add(grid, CellIsRule(operator="equal", formula=['"✗"'], fill=RED))
wp.column_dimensions["A"].width=22; wp.column_dimensions["B"].width=18; wp.column_dimensions["C"].width=10
wp.freeze_panes="D4"

out="/home/user/GUAVA-SEG/Training_Plan_JambuIn.xlsx"
wb.save(out); print(out, n)
