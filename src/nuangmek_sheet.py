"""Sheet 'Nuangmek 2025 Thailand' for training_images_metadata.xlsx.

Nuangmek et al. (2025), Front. Plant Sci. 16:1634557: pathogens of postharvest anthracnose and fruit rot of Indian
jujube, northern Thailand. Values typed from the paper (sections / tables cited in the sheet).
"""
from __future__ import annotations

from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

from metadata_extra_sheets import B, F, TITLE, header

STRAINS = [  # strain, species, disease, province, lesion mean (mm), SD, Duncan group, colony (mm, 1 week, 25 C)
    ("SDBR-CMU527", "Colletotrichum fructicola", "anthracnose", "Chiang Mai", 13.05, 1.64, "e", "55-70"),
    ("SDBR-CMU531", "Colletotrichum fructicola", "anthracnose", "Chiang Mai", 11.20, 1.20, "f", "55-70"),
    ("SDBR-CMU532", "Colletotrichum fructicola", "anthracnose", "Phayao", 9.95, 1.04, "g", "55-70"),
    ("SDBR-CMU528", "Colletotrichum siamense", "anthracnose", "Chiang Mai", 24.25, 0.94, "a", "70-85"),
    ("SDBR-CMU529", "Colletotrichum siamense", "anthracnose", "Chiang Mai", 22.95, 1.06, "b", "70-85"),
    ("SDBR-CMU530", "Colletotrichum siamense", "anthracnose", "Chiang Mai", 21.35, 1.02, "c", "70-85"),
    ("SDBR-CMU533", "Colletotrichum siamense", "anthracnose", "Phayao", 21.10, 1.30, "c", "70-85"),
    ("SDBR-CMU534", "Colletotrichum siamense", "anthracnose", "Phayao", 21.65, 1.08, "c", "70-85"),
    ("SDBR-CMU535", "Fusarium weifangense", "fruit rot", "Phayao", 14.85, 1.09, "d", "80-90"),
]

INFO = [
    ("Material", "Postharvest fruit from local markets (no leaves); cultivar not reported"),
    ("Places", "Chiang Mai and Phayao provinces, northern Thailand (no coordinates reported)"),
    ("Dates", "November 2024 - January 2025 (postharvest storage period)"),
    ("Samples", "10 fruits per location"),
    ("Symptoms: anthracnose", "Light to dark brown irregular lesions; orange conidial masses when moist"),
    ("Symptoms: fruit rot", "Soft, water-soaked, mushy tissue; white mycelium"),
    ("Lesion coverage", "20-60 % of the fruit surface"),
    ("Incidence, Chiang Mai", "15-20 % (storage 25-35 C, RH 60-75 %, 7-14 days; observed, not an experiment)"),
    ("Incidence, Phayao", "20-25 % (storage 27-35 C, RH 60-70 %, 7-14 days; observed, not an experiment)"),
]

FUNGICIDES = [  # name, group, dose ppm, C. siamense, C. fructicola, F. weifangense (classes as reported)
    ("Azoxystrobin (Amistar)", "QoI", "125", "ineffective (Discussion)", "ineffective", "ineffective"),
    ("Benalaxyl-M + mancozeb (Fantic M WG)", "phenylamide + dithiocarbamate", "80 + 1300",
     "effective (strains 529, 530, 533)", "suppressed", "effective"),
    ("Captan (Captan 50)", "phthalimide", "1000", "effective", "suppressed", "effective"),
    ("Carbendazim (Dazine)", "benzimidazole", "750", "ineffective (Discussion)", "ineffective", "complete"),
    ("Copper hydroxide (Funguran-OH)", "inorganic copper", "1540", "complete", "suppressed", "complete"),
    ("Copper oxychloride (Copina 85 WP)", "inorganic copper", "1700", "complete", "suppressed", "effective (highest)"),
    ("Cyproconazole (Alto)", "DMI", "60", "effective", "suppressed", "complete"),
    ("Difenoconazole (Score)", "DMI", "187", "effective", "highest inhibition", "effective"),
    ("Difenoconazole + azoxystrobin (Ortiva)", "DMI + QoI", "240 + 385", "effective", "suppressed", "effective"),
    ("Mancozeb (Newthane M-80)", "dithiocarbamate", "1300", "ineffective (Discussion)", "ineffective", "effective"),
]


def add_nuangmek(wb) -> None:
    ws = wb.create_sheet("Nuangmek 2025 Thailand")

    def put(r, c, v, f=F):
        cell = ws.cell(r, c, v)
        cell.font = f
        return cell

    put(1, 1, "Nuangmek et al. (2025): fungal pathogens of postharvest anthracnose and fruit rot in Indian jujube "
              "(Ziziphus mauritiana), northern Thailand", TITLE)
    put(2, 1, "Nuangmek, W. et al. (2025). Front. Plant Sci. 16:1634557. doi:10.3389/fpls.2025.1634557 (open access). "
              "All values are as reported in the paper (section / table given).")

    r = 4
    put(r, 1, "Sampling and observed storage conditions (Sec. 2.1, 3.1)", B)
    header(ws, r + 1, 1, ["item", "reported"])
    for k, (a, b) in enumerate(INFO):
        put(r + 2 + k, 1, a)
        put(r + 2 + k, 2, b)

    r = r + 3 + len(INFO)
    put(r, 1, "Pathogens and pathogenicity on wounded fruit (Sec. 2.5, 3.2-3.4; Tables 2-3)", B)
    put(r + 1, 1, "Test: 10 uL of 1e6 conidia/mL into 5 needle wounds; 25 C, RH 78 +- 2 %; lesion diameter at day 5; "
                  "10 replicates, run twice; Duncan test p < 0.05 (different letters differ).")
    hr = r + 2
    header(ws, hr, 1, ["strain", "species", "disease", "origin (province)", "species complex",
                       "lesion diameter day 5 (mm), mean", "SD", "Duncan group",
                       "colony on PDA after 1 week at 25 C (mm)"])
    for k, (s, sp, dis, org, m, sd, g, col) in enumerate(STRAINS):
        cx = "C. gloeosporioides complex" if sp.startswith("Colletotrichum") else "F. incarnatum-equiseti complex"
        for j, v in enumerate([s, sp, dis, org, cx, m, sd, g, col]):
            put(hr + 1 + k, 1 + j, v)
    first, last = hr + 1, hr + len(STRAINS)
    i = last + 1
    put(i, 1, "Control (sterile water)")
    put(i, 6, 0.0)
    put(i, 8, "h")
    put(i + 2, 1, "Mean lesion per species (Excel formulas)", B)
    for k, sp in enumerate(("Colletotrichum fructicola", "Colletotrichum siamense", "Fusarium weifangense")):
        put(i + 3 + k, 2, sp)
        c = put(i + 3 + k, 6, f"=AVERAGEIF($B${first}:$B${last},B{i + 3 + k},$F${first}:$F${last})")
        c.number_format = "0.00"
    put(i + 6, 1, "Time to complete fruit decay: C. siamense 7 days; F. weifangense 10-14 days; C. fructicola 12-15 days. "
                  "Virulence: C. siamense > F. weifangense > C. fructicola.")

    r = i + 8
    put(r, 1, "Fungicide tests on PDA at the recommended dose (Sec. 2.6, 3.5; Table 1). Classes as reported; the paper "
              "gives no numeric inhibition values in the text.", B)
    header(ws, r + 1, 1, ["fungicide (trade name)", "group", "dose (ppm)", "C. siamense", "C. fructicola",
                          "F. weifangense"])
    for k, row in enumerate(FUNGICIDES):
        for j, v in enumerate(row):
            put(r + 2 + k, 1 + j, v)
    r = r + 3 + len(FUNGICIDES)
    put(r, 1, "complete = 100 % inhibition; effective = at least 50 %; ineffective = below 50 %; suppressed = the paper "
              "says growth was suppressed without giving a class.")

    put(r + 2, 1, "How this project uses the paper", B)
    put(r + 3, 1, "The jujube anthracnose pathogens found here (C. fructicola, C. siamense) are in the C. gloeosporioides "
                  "complex, so the anthracnose weather rule uses the cardinal temperatures Salotti et al. (2022) measured "
                  "for that clade (sheet Anthracnose lab experiment).")
    put(r + 4, 1, "Limits: no temperature-series experiment in this paper; fruit, not leaves; Thailand, not Bangladesh.")

    for j, wdt in enumerate([36, 30, 16, 22, 30, 18, 8, 12, 22], 1):
        ws.column_dimensions[get_column_letter(j)].width = wdt
    ws.row_dimensions[hr].height = 45
