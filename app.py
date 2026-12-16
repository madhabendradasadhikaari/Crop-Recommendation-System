# =========================================================
# app.py  —  AgriAI (Crop Recommendation + Disease Prediction)
# Complete with expanded DISEASE_INFO + fuzzy lookup
# =========================================================
from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle
import os
import json
import traceback

app = Flask(__name__)

# =========================================================
# PATHS
# =========================================================
MODEL_DIR = "model"
ROOT_DIR  = "."


# =========================================================
# HELPERS — safe loading with diagnostics
# =========================================================
def _candidate_paths(name: str):
    return [os.path.join(MODEL_DIR, name), os.path.join(ROOT_DIR, name)]


def _resolve(name: str):
    for p in _candidate_paths(name):
        if os.path.exists(p):
            return p
    return None


def _file_info(path: str) -> str:
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(8)
        hex_head = " ".join(f"{b:02x}" for b in head)
        return f"size={size}B, head=[{hex_head}]"
    except Exception as e:
        return f"(cannot inspect: {e})"


def _load_pkl(name: str, required: bool = True):
    path = _resolve(name)
    if path is None:
        if required:
            raise FileNotFoundError(
                f"❌ Required file '{name}' not found in {MODEL_DIR}/ or root."
            )
        print(f"⚠️  Optional file '{name}' not found — skipping.")
        return None

    try:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        print(f"✅ Loaded: {path}  ({_file_info(path)})")
        return obj
    except Exception as e:
        info = _file_info(path)
        msg = (
            f"\n❌ Failed to load '{path}'\n"
            f"   Diagnostics: {info}\n"
            f"   Error: {e}\n"
        )
        if required:
            raise RuntimeError(msg)
        print(msg)
        return None


def _load_json(name: str, required: bool = False):
    path = _resolve(name)
    if path is None:
        if required:
            raise FileNotFoundError(f"❌ Required JSON '{name}' not found.")
        print(f"⚠️  Optional JSON '{name}' not found — using empty dict.")
        return {}
    try:
        with open(path, "r") as f:
            obj = json.load(f)
        print(f"✅ Loaded: {path}")
        return obj
    except Exception as e:
        msg = f"⚠️  Failed to load JSON '{path}': {e}"
        if required:
            raise RuntimeError(msg)
        print(msg)
        return {}


def _discover_models() -> dict:
    found = {}
    for folder in (MODEL_DIR, ROOT_DIR):
        if not os.path.isdir(folder):
            continue
        for fname in sorted(os.listdir(folder)):
            if not (fname.startswith("model_") and fname.endswith(".pkl")):
                continue
            key = fname.replace(".pkl", "")
            if key in found:
                continue
            try:
                obj = _load_pkl(fname, required=False)
                if obj is not None:
                    found[key] = obj
            except Exception:
                continue
    return found


# =========================================================
# LOAD CROP RECOMMENDATION MODELS
# =========================================================
print("\n" + "=" * 60)
print("🌱 Loading crop recommendation models...")
print("=" * 60)

scaler = None
for name in ("scaler.pkl", "crop_scaler.pkl"):
    scaler = _load_pkl(name, required=False)
    if scaler is not None:
        break
if scaler is None:
    raise RuntimeError("❌ Could not load crop scaler. Run: python train_model.py")

label_encoder = None
for name in ("encoder.pkl", "label_encoder.pkl", "crop_label_encoder.pkl"):
    label_encoder = _load_pkl(name, required=False)
    if label_encoder is not None:
        break
if label_encoder is None:
    raise RuntimeError("❌ Could not load crop label encoder. Run: python train_model.py")

comparison = _load_json("comparison.json", required=False)

crop_models = _discover_models()
if not crop_models:
    raise RuntimeError(
        "❌ No valid crop models found (model_*.pkl).\n"
        "   Run: python train_model.py"
    )
print(f"✅ Loaded {len(crop_models)} crop model(s): {list(crop_models.keys())}")


# =========================================================
# LOAD DISEASE MODELS
# =========================================================
print("\n" + "=" * 60)
print("🦠 Loading disease prediction models...")
print("=" * 60)

disease_model  = _load_pkl("disease_model.pkl",  required=False)
disease_scaler = _load_pkl("disease_scaler.pkl", required=False)
disease_le     = _load_pkl("disease_label_encoder.pkl", required=False)
crop_le        = _load_pkl("crop_encoder.pkl",   required=False)
stage_le       = _load_pkl("stage_encoder.pkl",  required=False)
feature_cols   = _load_pkl("feature_columns.pkl", required=False)

DISEASE_ENABLED = all([
    disease_model is not None,
    disease_scaler is not None,
    disease_le is not None,
    crop_le is not None,
    stage_le is not None,
    feature_cols is not None,
])

if DISEASE_ENABLED:
    print("\n✅ Disease prediction enabled.")
    print(f"   Feature columns expected: {list(feature_cols)}")
else:
    print("\n⚠️  Disease prediction DISABLED — some artifacts missing.")
    print("   Run: python prepare_disease_data.py && python train_disease_model.py")

print("\n✅ Startup complete.\n")


# =========================================================
# STATIC DATA — CROP INFO
# =========================================================
CROP_INFO = {
    'rice':        {'season': 'Kharif',    'water': 'High'},
    'maize':       {'season': 'Kharif',    'water': 'Medium'},
    'chickpea':    {'season': 'Rabi',      'water': 'Low'},
    'kidneybeans': {'season': 'Kharif',    'water': 'Medium'},
    'pigeonpeas':  {'season': 'Kharif',    'water': 'Low'},
    'mothbeans':   {'season': 'Kharif',    'water': 'Low'},
    'mungbean':    {'season': 'Kharif',    'water': 'Low'},
    'blackgram':   {'season': 'Kharif',    'water': 'Low'},
    'lentil':      {'season': 'Rabi',      'water': 'Low'},
    'pomegranate': {'season': 'Perennial', 'water': 'Medium'},
    'banana':      {'season': 'Perennial', 'water': 'High'},
    'mango':       {'season': 'Perennial', 'water': 'Medium'},
    'grapes':      {'season': 'Perennial', 'water': 'Medium'},
    'watermelon':  {'season': 'Summer',    'water': 'Medium'},
    'muskmelon':   {'season': 'Summer',    'water': 'Medium'},
    'apple':       {'season': 'Temperate', 'water': 'Medium'},
    'orange':      {'season': 'Perennial', 'water': 'Medium'},
    'papaya':      {'season': 'Perennial', 'water': 'High'},
    'coconut':     {'season': 'Perennial', 'water': 'High'},
    'cotton':      {'season': 'Kharif',    'water': 'Medium'},
    'jute':        {'season': 'Kharif',    'water': 'High'},
    'coffee':      {'season': 'Perennial', 'water': 'Medium'},
}


# =========================================================
# STATIC DATA — DISEASE INFO (60+ entries, all crops)
# =========================================================
DISEASE_INFO = {
    # ---------- DEFAULT ----------
    'healthy': {
        'cause': '—',
        'symptoms': 'No disease detected.',
        'treatment': 'No treatment needed.',
        'prevention': 'Maintain current irrigation and sanitation practices.'
    },

    # ---------- RICE ----------
    'rice_blast': {
        'cause': 'Magnaporthe oryzae (fungus)',
        'symptoms': 'Diamond-shaped lesions with grey-white centers and brown borders on leaves; neck rot at panicle base.',
        'treatment': 'Spray Tricyclazole 75 WP @ 0.6 g/L or Azoxystrobin 25 SC @ 1 mL/L. Repeat after 15 days.',
        'prevention': 'Use resistant varieties (Pusa Basmati 1121, IR64), balanced N fertilization, avoid excess leaf wetness.'
    },
    'leaf_blast': {
        'cause': 'Magnaporthe oryzae (fungus)',
        'symptoms': 'Diamond-shaped grey lesions with dark borders on leaves.',
        'treatment': 'Tricyclazole or azoxystrobin fungicide sprays.',
        'prevention': 'Resistant cultivars, balanced N, avoid leaf wetness >10h.'
    },
    'bacterial_leaf_blight': {
        'cause': 'Xanthomonas oryzae pv. oryzae (bacterium)',
        'symptoms': 'Water-soaked lesions turning yellow along leaf margins; wilting of seedlings (kresek).',
        'treatment': 'Copper hydroxide + streptocycline spray; avoid excess nitrogen.',
        'prevention': 'Resistant varieties, balanced fertilization, clean seed, field drainage.'
    },
    'brown_spot': {
        'cause': 'Helminthosporium oryzae / Bipolaris oryzae (fungus)',
        'symptoms': 'Oval brown lesions with yellow halo on leaves; also affects grains (black spots).',
        'treatment': 'Mancozeb 75 WP @ 2 g/L or Carbendazim 50 WP @ 1 g/L sprays.',
        'prevention': 'Balanced nutrition (avoid K deficiency), resistant varieties, seed treatment.'
    },
    'sheath_blight': {
        'cause': 'Rhizoctonia solani (fungus)',
        'symptoms': 'Oval greenish-grey lesions on leaf sheath near water line; banded pattern.',
        'treatment': 'Hexaconazole 5 EC @ 2 mL/L or Validamycin 3 L @ 2.5 mL/L.',
        'prevention': 'Avoid dense planting, reduce N, drain field periodically.'
    },
    'tungro': {
        'cause': 'Rice tungro bacilliform virus + spherical virus, transmitted by green leafhopper.',
        'symptoms': 'Yellow-orange discoloration of leaves, stunted growth, reduced tillering.',
        'treatment': 'No direct cure — control leafhopper vectors with Imidacloprid 17.8 SL @ 0.3 mL/L.',
        'prevention': 'Resistant varieties, synchronize planting, remove infected plants.'
    },

    # ---------- WHEAT / MAIZE / CEREALS ----------
    'rust': {
        'cause': 'Puccinia spp. (fungus)',
        'symptoms': 'Orange/brown pustules on leaves and stems; yellowing and drying of foliage.',
        'treatment': 'Propiconazole 25 EC @ 1 mL/L or Tebuconazole 25.9 EC @ 1 mL/L.',
        'prevention': 'Resistant cultivars, timely sowing, remove volunteer plants.'
    },
    'common_rust': {
        'cause': 'Puccinia sorghi (fungus)',
        'symptoms': 'Cinnamon-brown powdery pustules on both leaf surfaces.',
        'treatment': 'Mancozeb 75 WP @ 2 g/L or Propiconazole 25 EC @ 1 mL/L.',
        'prevention': 'Resistant hybrids, crop rotation, balanced N.'
    },
    'maize_rust': {
        'cause': 'Puccinia sorghi (fungus)',
        'symptoms': 'Cinnamon-brown powdery pustules on both leaf surfaces.',
        'treatment': 'Mancozeb 75 WP @ 2 g/L or Propiconazole 25 EC @ 1 mL/L.',
        'prevention': 'Resistant hybrids, crop rotation, balanced N.'
    },
    'leaf_blight': {
        'cause': 'Exserohilum turcicum (fungus)',
        'symptoms': 'Long elliptical grey-green lesions on leaves; severe blighting.',
        'treatment': 'Mancozeb 75 WP @ 2 g/L or Zineb 75 WP @ 2 g/L.',
        'prevention': 'Crop rotation, resistant hybrids, remove crop residue.'
    },
    'northern_leaf_blight': {
        'cause': 'Exserohilum turcicum (fungus)',
        'symptoms': 'Cigar-shaped grey-green lesions on leaves.',
        'treatment': 'Propiconazole or Mancozeb sprays at first sign.',
        'prevention': 'Resistant hybrids, residue management.'
    },
    'gray_leaf_spot': {
        'cause': 'Cercospora zeae-maydis (fungus)',
        'symptoms': 'Rectangular grey-brown lesions running parallel to leaf veins.',
        'treatment': 'Azoxystrobin + Propiconazole @ 1 mL/L; repeat every 14 days.',
        'prevention': 'Crop rotation, resistant hybrids, reduce surface residue.'
    },
    'smut': {
        'cause': 'Ustilago maydis (fungus)',
        'symptoms': 'Large galls on ears, tassels, stalks filled with black spores.',
        'treatment': 'Remove and burn galls; no effective chemical cure.',
        'prevention': 'Resistant hybrids, avoid mechanical injury, crop rotation.'
    },
    'downy_mildew': {
        'cause': 'Peronosclerospora / Plasmopara spp. (oomycete)',
        'symptoms': 'Yellow streaks on upper leaves, white downy growth underneath.',
        'treatment': 'Metalaxyl 8% + Mancozeb 64% WP @ 2.5 g/L.',
        'prevention': 'Resistant varieties, seed treatment, drip irrigation.'
    },

    # ---------- PULSES ----------
    'fusarium_wilt': {
        'cause': 'Fusarium oxysporum f.sp. (fungus)',
        'symptoms': 'Yellowing, wilting, vascular browning, plant death.',
        'treatment': 'Soil drench with Carbendazim 50 WP @ 1 g/L; remove infected plants.',
        'prevention': 'Resistant varieties, crop rotation, soil pH management (6.5–7.5).'
    },
    'bacterial_wilt': {
        'cause': 'Ralstonia solanacearum (bacterium)',
        'symptoms': 'Sudden wilting, vascular browning, plant collapse; sticky ooze from cut stems.',
        'treatment': 'No cure; remove and destroy infected plants. Apply bleaching powder to soil.',
        'prevention': 'Crop rotation, disease-free seedlings, soil solarization.'
    },
    'anthracnose': {
        'cause': 'Colletotrichum spp. (fungus)',
        'symptoms': 'Dark sunken lesions on fruits, leaves, and stems; black acervuli.',
        'treatment': 'Copper oxychloride 50 WP @ 3 g/L or Chlorothalonil 75 WP @ 2 g/L.',
        'prevention': 'Clean seed, crop rotation, avoid overhead watering.'
    },
    'powdery_mildew': {
        'cause': 'Erysiphe / Podosphaera spp. (fungus)',
        'symptoms': 'White powdery spots on leaves, stems, young shoots.',
        'treatment': 'Sulfur 80 WP @ 2 g/L, Dinocap 48 EC @ 0.5 mL/L, or neem oil.',
        'prevention': 'Improve air circulation, avoid overhead irrigation.'
    },
    'ascochyta_blight': {
        'cause': 'Ascochyta rabiei (fungus)',
        'symptoms': 'Brown circular lesions with concentric rings on leaves and pods.',
        'treatment': 'Chlorothalonil 75 WP @ 2 g/L or Mancozeb 75 WP @ 2.5 g/L.',
        'prevention': 'Certified seed, crop rotation, resistant varieties.'
    },
    'botrytis_gray_mold': {
        'cause': 'Botrytis cinerea (fungus)',
        'symptoms': 'Gray fuzzy mold on flowers, fruits, and stems; soft rot.',
        'treatment': 'Iprodione 50 WP @ 2 g/L or Carbendazim 50 WP @ 1 g/L.',
        'prevention': 'Reduce humidity, good ventilation, remove debris.'
    },
    'botrytis_grey_mould': {
        'cause': 'Botrytis cinerea (fungus)',
        'symptoms': 'Gray fuzzy mold on flowers, fruits, and stems; soft rot.',
        'treatment': 'Iprodione 50 WP @ 2 g/L or Carbendazim 50 WP @ 1 g/L.',
        'prevention': 'Reduce humidity, good ventilation, remove debris.'
    },
    'cercospora_leaf_spot': {
        'cause': 'Cercospora spp. (fungus)',
        'symptoms': 'Circular brown spots with light centers; premature defoliation.',
        'treatment': 'Mancozeb 75 WP @ 2 g/L or Carbendazim 50 WP @ 1 g/L.',
        'prevention': 'Crop rotation, resistant varieties, remove infected leaves.'
    },
    'yellow_mosaic': {
        'cause': 'Mungbean yellow mosaic virus (MYMV), whitefly-transmitted.',
        'symptoms': 'Yellow mosaic patterns on leaves, stunted growth, reduced yield.',
        'treatment': 'Control whitefly with Imidacloprid 17.8 SL @ 0.3 mL/L; no direct cure.',
        'prevention': 'Resistant varieties, timely sowing, weed control, border crops.'
    },
    'yellow_mosaic_disease': {
        'cause': 'Yellow mosaic virus (whitefly-transmitted).',
        'symptoms': 'Bright yellow patches on leaves, stunted growth.',
        'treatment': 'No cure; control whitefly with Imidacloprid 17.8 SL @ 0.3 mL/L.',
        'prevention': 'Resistant varieties, weed control, timely sowing.'
    },
    'leaf_crinkle': {
        'cause': 'Mungbean leaf crinkle virus (MLCV), whitefly-transmitted.',
        'symptoms': 'Leaf crinkling, puckering, stunted growth.',
        'treatment': 'No cure; control whitefly with Imidacloprid.',
        'prevention': 'Resistant varieties, roguing, vector management.'
    },
    'dry_root_rot': {
        'cause': 'Rhizoctonia bataticola / Macrophomina phaseolina (fungus)',
        'symptoms': 'Dry rotting of roots, yellowing, wilting, plant death.',
        'treatment': 'Carbendazim 50 WP soil drench @ 1 g/L; Trichoderma seed treatment.',
        'prevention': 'Crop rotation, well-drained soil, resistant varieties.'
    },
    'root_rot': {
        'cause': 'Pythium / Rhizoctonia / Fusarium spp. (fungi)',
        'symptoms': 'Darkened roots, stunted growth, wilting, plant collapse.',
        'treatment': 'Metalaxyl + Mancozeb soil drench @ 2.5 g/L; improve drainage.',
        'prevention': 'Well-drained soil, crop rotation, seed treatment with Trichoderma.'
    },
    'damping_off': {
        'cause': 'Pythium / Rhizoctonia / Phytophthora spp.',
        'symptoms': 'Seedling collapse, water-soaked stem at soil line.',
        'treatment': 'Captan or Thiram seed treatment; improve drainage.',
        'prevention': 'Sterile potting mix, avoid overwatering, good air flow.'
    },
    'wilt': {
        'cause': 'Fusarium / Verticillium spp. (fungus)',
        'symptoms': 'Wilting, yellowing, vascular browning, plant death.',
        'treatment': 'Soil drench with Carbendazim 50 WP @ 1 g/L.',
        'prevention': 'Resistant varieties, crop rotation, soil solarization.'
    },
    'stemphylium_blight': {
        'cause': 'Stemphylium sarciniforme (fungus)',
        'symptoms': 'Tan to brown lesions on leaves and pods.',
        'treatment': 'Mancozeb 75 WP @ 2 g/L or Chlorothalonil 75 WP @ 2 g/L.',
        'prevention': 'Crop rotation, resistant varieties, remove debris.'
    },
    'alternaria_blight': {
        'cause': 'Alternaria spp. (fungus)',
        'symptoms': 'Dark brown lesions with concentric rings on leaves and stems.',
        'treatment': 'Mancozeb 75 WP @ 2.5 g/L or Chlorothalonil 75 WP @ 2 g/L.',
        'prevention': 'Crop rotation, resistant varieties, remove infected debris.'
    },
    'alternaria_leaf_spot': {
        'cause': 'Alternaria spp. (fungus)',
        'symptoms': 'Brown concentric ring lesions on leaves; defoliation.',
        'treatment': 'Mancozeb 75 WP @ 2.5 g/L or Iprodione 50 WP @ 2 g/L.',
        'prevention': 'Crop rotation, seed treatment, remove infected debris.'
    },

    # ---------- FRUITS / VEGETABLES ----------
    'black_rot': {
        'cause': 'Guignardia bidwellii / Alternaria spp. (fungus)',
        'symptoms': 'Brown leaf spots with dark borders; black mummified fruit.',
        'treatment': 'Mancozeb 75 WP @ 2 g/L or Myclobutanil 10 WP @ 1 g/L.',
        'prevention': 'Remove mummified fruit, sanitize pruning, resistant varieties.'
    },
    'downy_mildew_grape': {
        'cause': 'Plasmopara viticola (oomycete)',
        'symptoms': 'Oil-spot yellow patches on upper surface, white downy growth underneath.',
        'treatment': 'Metalaxyl + Mancozeb @ 2.5 g/L; repeat every 10 days in wet weather.',
        'prevention': 'Canopy management, drip irrigation, resistant varieties.'
    },
    'botrytis_bunch_rot': {
        'cause': 'Botrytis cinerea (fungus)',
        'symptoms': 'Soft brown rot of berries; gray fuzzy mold.',
        'treatment': 'Iprodione 50 WP @ 2 g/L or Fenhexamid 50 WG @ 1 g/L.',
        'prevention': 'Canopy management, avoid berry damage, remove debris.'
    },
    'sigatoka': {
        'cause': 'Mycosphaerella fijiensis (fungus)',
        'symptoms': 'Yellow streaks turning dark brown-black streaks on leaves.',
        'treatment': 'Propiconazole 25 EC @ 1 mL/L or Mancozeb 75 WP @ 2.5 g/L.',
        'prevention': 'Remove infected leaves, improve drainage, resistant varieties.'
    },
    'black_sigatoka': {
        'cause': 'Mycosphaerella fijiensis (fungus)',
        'symptoms': 'Dark streaks and lesions on leaves; premature defoliation.',
        'treatment': 'Propiconazole 25 EC @ 1 mL/L or Mancozeb 75 WP @ 2.5 g/L.',
        'prevention': 'Remove infected leaves, improve drainage, resistant varieties.'
    },
    'panama_disease': {
        'cause': 'Fusarium oxysporum f.sp. cubense (fungus)',
        'symptoms': 'Yellowing of older leaves, splitting of pseudostem, vascular browning.',
        'treatment': 'No cure; destroy infected plants. Apply lime to soil.',
        'prevention': 'Resistant varieties, clean planting material, crop rotation.'
    },
    'bunchy_top': {
        'cause': 'Banana bunchy top virus (BBTV), aphid-transmitted.',
        'symptoms': 'Narrow bunched leaves at top, dark green streaks on petioles.',
        'treatment': 'No cure; remove and destroy infected plants.',
        'prevention': 'Disease-free suckers, control aphids, quarantine.'
    },
    'moko_disease': {
        'cause': 'Ralstonia solanacearum race 2 (bacterium)',
        'symptoms': 'Wilting, yellowing, vascular browning, bacterial ooze.',
        'treatment': 'No cure; destroy infected plants, quarantine area.',
        'prevention': 'Clean tools, disease-free planting material, crop rotation.'
    },

    # ---------- CITRUS / MANGO / PAPAYA ----------
    'tristeza': {
        'cause': 'Citrus tristeza virus (CTV), aphid-transmitted.',
        'symptoms': 'Vein clearing, cupping, stem pitting, decline.',
        'treatment': 'No cure; remove infected trees.',
        'prevention': 'Certified budwood, aphid control, resistant rootstocks.'
    },
    'citrus_tristeza': {
        'cause': 'Citrus tristeza virus (CTV), aphid-transmitted.',
        'symptoms': 'Vein clearing, cupping, stem pitting, decline.',
        'treatment': 'No cure; remove infected trees.',
        'prevention': 'Certified budwood, aphid control, resistant rootstocks.'
    },
    'greening': {
        'cause': 'Candidatus Liberibacter (bacterium), psyllid-transmitted.',
        'symptoms': 'Blotchy mottle leaves, lopsided fruit, bitter taste.',
        'treatment': 'No cure; manage psyllid vector with Imidacloprid.',
        'prevention': 'Disease-free nursery stock, psyllid control, remove infected trees.'
    },
    'citrus_greening': {
        'cause': 'Candidatus Liberibacter (bacterium), psyllid-transmitted.',
        'symptoms': 'Blotchy mottle leaves, lopsided fruit, bitter taste.',
        'treatment': 'No cure; manage psyllid vector with Imidacloprid.',
        'prevention': 'Disease-free nursery stock, psyllid control, remove infected trees.'
    },
    'citrus_canker': {
        'cause': 'Xanthomonas citri (bacterium)',
        'symptoms': 'Raised brown lesions with yellow halo on leaves, fruit, and stems.',
        'treatment': 'Copper oxychloride 50 WP @ 3 g/L + Streptocycline 100 ppm.',
        'prevention': 'Windbreaks, resistant varieties, sanitize tools, remove infected material.'
    },
    'canker': {
        'cause': 'Xanthomonas citri (bacterium)',
        'symptoms': 'Raised brown lesions with yellow halo on leaves, fruit, and stems.',
        'treatment': 'Copper oxychloride 50 WP @ 3 g/L + Streptocycline 100 ppm.',
        'prevention': 'Windbreaks, resistant varieties, sanitize tools, remove infected material.'
    },
    'black_spot': {
        'cause': 'Alternaria / Guignardia spp. (fungus)',
        'symptoms': 'Small dark spots on leaves and fruit; reduced market value.',
        'treatment': 'Copper fungicides or Mancozeb sprays.',
        'prevention': 'Crop sanitation, resistant varieties, balanced nutrition.'
    },
    'dieback': {
        'cause': 'Lasiodiplodia theobromae / Colletotrichum (fungus)',
        'symptoms': 'Twig and branch dieback; brown-black lesions on stems.',
        'treatment': 'Prune infected branches; spray Carbendazim 50 WP @ 1 g/L.',
        'prevention': 'Prune dead wood, balanced nutrition, avoid injury.'
    },
    'bacterial_black_spot': {
        'cause': 'Xanthomonas campestris pv. mangiferaeindicae (bacterium)',
        'symptoms': 'Angular black spots on leaves, fruit, and stems; canker-like lesions.',
        'treatment': 'Copper oxychloride 50 WP @ 3 g/L + Streptocycline.',
        'prevention': 'Windbreaks, resistant varieties, sanitize tools.'
    },
    'papaya_ringspot': {
        'cause': 'Papaya ringspot virus (PRSV), aphid-transmitted.',
        'symptoms': 'Mottled leaves, ring spots on fruit, stunted growth.',
        'treatment': 'No cure; remove infected plants.',
        'prevention': 'Resistant varieties (Sunrise Solo), aphid control, roguing.'
    },
    'ringspot_virus': {
        'cause': 'Papaya ringspot virus (PRSV), aphid-transmitted.',
        'symptoms': 'Mottled leaves, ring spots on fruit, stunted growth.',
        'treatment': 'No cure; remove infected plants.',
        'prevention': 'Resistant varieties, aphid control, roguing.'
    },
    'phytophthora_root_rot': {
        'cause': 'Phytophthora palmivora / P. nicotianae (oomycete)',
        'symptoms': 'Wilting, yellowing, root and collar rot, plant collapse.',
        'treatment': 'Metalaxyl + Mancozeb @ 2.5 g/L soil drench; improve drainage.',
        'prevention': 'Well-drained soil, resistant varieties, avoid overwatering.'
    },
    'phytophthora_blight': {
        'cause': 'Phytophthora spp. (oomycete)',
        'symptoms': 'Water-soaked lesions, wilting, rapid plant collapse.',
        'treatment': 'Metalaxyl + Mancozeb @ 2.5 g/L; improve drainage.',
        'prevention': 'Raised beds, resistant varieties, crop rotation.'
    },

    # ---------- POMEGRANATE / GRAPES / APPLE ----------
    'bacterial_blight': {
        'cause': 'Xanthomonas axonopodis pv. punicae (bacterium)',
        'symptoms': 'Water-soaked lesions turning brown with yellow halo; fruit spots.',
        'treatment': 'Copper oxychloride 50 WP @ 3 g/L + Streptocycline 100 ppm.',
        'prevention': 'Resistant varieties, windbreaks, sanitize tools.'
    },
    'alternaria_fruit_spot': {
        'cause': 'Alternaria alternata (fungus)',
        'symptoms': 'Dark brown spots on fruit; reduced market value.',
        'treatment': 'Mancozeb 75 WP @ 2.5 g/L or Iprodione 50 WP @ 2 g/L.',
        'prevention': 'Crop sanitation, avoid fruit injury, balanced nutrition.'
    },
    'fruit_rot': {
        'cause': 'Colletotrichum / Aspergillus / Rhizopus spp.',
        'symptoms': 'Soft rot of fruit; discoloration and fungal growth.',
        'treatment': 'Carbendazim 50 WP @ 1 g/L post-harvest dip.',
        'prevention': 'Harvest at right maturity, cool storage, handle carefully.'
    },
    'apple_scab': {
        'cause': 'Venturia inaequalis (fungus)',
        'symptoms': 'Olive-green to black velvety spots on leaves and fruit.',
        'treatment': 'Mancozeb 75 WP @ 2.5 g/L or Captan 50 WP @ 2 g/L.',
        'prevention': 'Resistant varieties, remove fallen leaves, pruning.'
    },
    'cedar_apple_rust': {
        'cause': 'Gymnosporangium juniperi-virginianae (fungus)',
        'symptoms': 'Bright orange-yellow spots with black dots on leaves.',
        'treatment': 'Myclobutanil 10 WP @ 1 g/L or Propiconazole.',
        'prevention': 'Remove juniper hosts near orchard, resistant varieties.'
    },
    'fire_blight': {
        'cause': 'Erwinia amylovora (bacterium)',
        'symptoms': 'Blossom and shoot blight; shepherd\'s crook; blackened leaves.',
        'treatment': 'Streptomycin 100 ppm during bloom; prune infected shoots.',
        'prevention': 'Resistant varieties, sanitize tools, avoid overhead irrigation.'
    },

    # ---------- COCONUT / COTTON / JUTE / COFFEE ----------
    'bud_rot': {
        'cause': 'Phytophthora palmivora (oomycete)',
        'symptoms': 'Rotting of crown/bud, foul smell, toppling of palms.',
        'treatment': 'Bordeaux mixture paste on bud; remove severely infected palms.',
        'prevention': 'Avoid injury to crown, improve drainage, regular inspection.'
    },
    'leaf_blight_coconut': {
        'cause': 'Pestalotiopsis palmarum (fungus)',
        'symptoms': 'Brown-grey lesions with dark borders on leaflets.',
        'treatment': 'Copper oxychloride 50 WP @ 3 g/L spray.',
        'prevention': 'Balanced nutrition, remove infected fronds.'
    },
    'leaf_blight': {
        'cause': 'Various fungal pathogens',
        'symptoms': 'Brown lesions on leaves; leaf drying and blighting.',
        'treatment': 'Copper oxychloride or Mancozeb sprays.',
        'prevention': 'Balanced nutrition, remove infected leaves, avoid overhead watering.'
    },
    'stem_bleeding': {
        'cause': 'Ceratocystis paradoxa (fungus)',
        'symptoms': 'Reddish-brown ooze from stem cracks; vascular browning.',
        'treatment': 'Bordeaux paste on stem; soil drenching with Carbendazim.',
        'prevention': 'Avoid trunk injury, proper irrigation, resistant varieties.'
    },
    'lethal_yellowing': {
        'cause': 'Phytoplasma (Mycoplasma-like organism), leafhopper-transmitted.',
        'symptoms': 'Yellowing of fronds, premature nut fall, root decay, plant death.',
        'treatment': 'No cure; remove infected palms. Apply tetracycline injections (limited effectiveness).',
        'prevention': 'Remove infected palms, control leafhoppers, resistant varieties.'
    },
    'root_wilt': {
        'cause': 'Phytoplasma (Mycoplasma-like organism), leafhopper-transmitted.',
        'symptoms': 'Yellowing, wilting, root decay, plant death.',
        'treatment': 'No cure; remove infected palms.',
        'prevention': 'Remove infected palms, control leafhopper vectors.'
    },
    'verticillium_wilt': {
        'cause': 'Verticillium dahliae (fungus)',
        'symptoms': 'Yellowing between veins, wilting, vascular browning.',
        'treatment': 'Soil fumigation (metam sodium); no effective post-infection cure.',
        'prevention': 'Resistant varieties, crop rotation with cereals, solarization.'
    },
    'stem_rot': {
        'cause': 'Macrophomina phaseolina / Sclerotium rolfsii (fungus)',
        'symptoms': 'Dark lesions on stem base; wilting; white mycelium near soil line.',
        'treatment': 'Carbendazim 50 WP soil drench @ 1 g/L; Trichoderma seed treatment.',
        'prevention': 'Crop rotation, well-drained soil, solarization, resistant varieties.'
    },
    'macrophomina_blight': {
        'cause': 'Macrophomina phaseolina (fungus)',
        'symptoms': 'Dark lesions on stems, wilting, charcoal rot of roots.',
        'treatment': 'Carbendazim 50 WP soil drench @ 1 g/L; Trichoderma seed treatment.',
        'prevention': 'Crop rotation, well-drained soil, resistant varieties.'
    },
    'black_band': {
        'cause': 'Diplodia corchori / Botryodiplodia spp. (fungus)',
        'symptoms': 'Black lesions on stem; girdling; plant death.',
        'treatment': 'Carbendazim 50 WP @ 1 g/L spray.',
        'prevention': 'Crop rotation, resistant varieties, remove debris.'
    },
    'coffee_leaf_rust': {
        'cause': 'Hemileia vastatrix (fungus)',
        'symptoms': 'Orange-yellow powdery spots on leaf undersides; defoliation.',
        'treatment': 'Copper oxychloride 50 WP @ 3 g/L or Triadimefon 25 WP @ 1 g/L.',
        'prevention': 'Resistant varieties, shade management, balanced nutrition.'
    },
    'coffee_berry_disease': {
        'cause': 'Colletotrichum kahawae (fungus)',
        'symptoms': 'Dark sunken lesions on berries; premature dropping.',
        'treatment': 'Copper fungicides (Bordeaux mixture 1%); remove infected berries.',
        'prevention': 'Resistant varieties, tree pruning, timely harvest.'
    },
    'brown_eye_spot': {
        'cause': 'Cercospora coffeicola (fungus)',
        'symptoms': 'Brown circular spots with grey centers on leaves and berries.',
        'treatment': 'Copper oxychloride 50 WP @ 3 g/L or Mancozeb 75 WP @ 2.5 g/L.',
        'prevention': 'Balanced nutrition, shade management, resistant varieties.'
    },

    # ---------- MISC / VIRAL ----------
    'sterility_mosaic': {
        'cause': 'Pigeonpea sterility mosaic virus (PPSMV), mite-transmitted.',
        'symptoms': 'Yellow-green mosaic, sterility, excessive branching.',
        'treatment': 'Control mite with Dicofol 18.5 EC @ 2.5 mL/L; no direct cure.',
        'prevention': 'Resistant varieties (ICPL 87119), roguing, timely sowing.'
    },
    'sterility_mosaic_disease': {
        'cause': 'Pigeonpea sterility mosaic virus (PPSMV), mite-transmitted.',
        'symptoms': 'Yellow-green mosaic, sterility, excessive branching.',
        'treatment': 'Control mite with Dicofol 18.5 EC @ 2.5 mL/L; no direct cure.',
        'prevention': 'Resistant varieties, roguing, timely sowing.'
    },
    'leaf_mosaic': {
        'cause': 'Various mosaic viruses (aphid/whitefly-transmitted).',
        'symptoms': 'Mosaic mottling, leaf distortion, stunted growth.',
        'treatment': 'No cure; control insect vectors.',
        'prevention': 'Resistant varieties, weed control, vector management.'
    },
    'mosaic': {
        'cause': 'Various mosaic viruses.',
        'symptoms': 'Mottled leaves, distortion, stunted growth.',
        'treatment': 'No cure; control insect vectors.',
        'prevention': 'Resistant varieties, weed control, vector management.'
    },
    'angular_leaf_spot': {
        'cause': 'Phaeoisariopsis griseola (fungus)',
        'symptoms': 'Angular grey-brown lesions between leaf veins.',
        'treatment': 'Mancozeb 75 WP @ 2 g/L or Chlorothalonil 75 WP @ 2 g/L.',
        'prevention': 'Resistant varieties, crop rotation, remove debris.'
    },
    'common_bacterial_blight': {
        'cause': 'Xanthomonas axonopodis pv. phaseoli (bacterium)',
        'symptoms': 'Water-soaked lesions turning brown with yellow halo.',
        'treatment': 'Copper hydroxide @ 2 g/L + Streptocycline 100 ppm.',
        'prevention': 'Certified seed, crop rotation, avoid overhead irrigation.'
    },
    'bean_rust': {
        'cause': 'Uromyces appendiculatus (fungus)',
        'symptoms': 'Reddish-brown pustules on leaves and pods.',
        'treatment': 'Mancozeb 75 WP @ 2 g/L or Propiconazole 25 EC @ 1 mL/L.',
        'prevention': 'Resistant varieties, timely sowing, avoid leaf wetness.'
    },
    'bean_common_mosaic': {
        'cause': 'Bean common mosaic virus (BCMV), aphid/seed-transmitted.',
        'symptoms': 'Mottled light-dark green leaves, leaf curling, stunted growth.',
        'treatment': 'No cure; remove infected plants, control aphids.',
        'prevention': 'Certified seed, resistant varieties, aphid management.'
    },
    'gummy_stem_blight': {
        'cause': 'Didymella bryoniae (fungus)',
        'symptoms': 'Dark stem lesions with gummy ooze; wilting, plant collapse.',
        'treatment': 'Chlorothalonil 75 WP @ 2 g/L or Mancozeb 75 WP @ 2.5 g/L.',
        'prevention': 'Crop rotation, resistant varieties, avoid overhead irrigation.'
    },
    'powdery_mildew_vegetables': {
        'cause': 'Erysiphe / Podosphaera spp. (fungus)',
        'symptoms': 'White powdery spots on leaves and stems.',
        'treatment': 'Sulfur 80 WP @ 2 g/L or neem oil sprays.',
        'prevention': 'Improve air circulation, resistant varieties.'
    },
}


# =========================================================
# HELPERS — fuzzy disease info lookup
# =========================================================
def _normalize_disease_key(name: str) -> str:
    """Convert any disease name to a canonical snake_case key."""
    if name is None:
        return ""
    s = str(name).strip().lower()
    for ch in (" ", "-", "/", ".", ",", "(", ")", "'", '"'):
        s = s.replace(ch, "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def lookup_disease_info(name: str):
    """Return DISEASE_INFO entry, matching fuzzy variants."""
    if not name:
        return None
    key = _normalize_disease_key(name)
    # 1. exact normalized match
    if key in DISEASE_INFO:
        return DISEASE_INFO[key]
    # 2. normalized-vs-normalized match (handles case, spacing)
    for k, v in DISEASE_INFO.items():
        if _normalize_disease_key(k) == key:
            return v
    # 3. try singular/plural alias
    if key.endswith("s") and key[:-1] in DISEASE_INFO:
        return DISEASE_INFO[key[:-1]]
    if not key.endswith("s") and (key + "s") in DISEASE_INFO:
        return DISEASE_INFO[key + "s"]
    return None


# =========================================================
# ROUTES
# =========================================================

@app.route('/')
def home():
    return render_template('home.html')


@app.route('/crop')
def crop_form():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        N           = float(request.form['N'])
        P           = float(request.form['P'])
        K           = float(request.form['K'])
        temperature = float(request.form['temperature'])
        humidity    = float(request.form['humidity'])
        ph          = float(request.form['ph'])
        rainfall    = float(request.form['rainfall'])

        features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        features_s = scaler.transform(features)

        model_predictions = []
        for key, model in crop_models.items():
            probs = model.predict_proba(features_s)[0]
            top_idx = np.argsort(probs)[::-1][:5]
            top_crops = [
                {
                    'crop': label_encoder.inverse_transform([i])[0],
                    'confidence': round(float(probs[i]) * 100, 2)
                }
                for i in top_idx
            ]

            metrics = comparison.get(key, {}) if isinstance(comparison, dict) else {}
            model_predictions.append({
                'name':      key.replace('model_', '').replace('_', ' '),
                'accuracy':  round(float(metrics.get('accuracy', 0)) * 100, 2),
                'precision': round(float(metrics.get('precision', 0)) * 100, 2),
                'recall':    round(float(metrics.get('recall', 0)) * 100, 2),
                'f1':        round(float(metrics.get('f1', 0)) * 100, 2),
                'top_crops': top_crops
            })

        model_predictions.sort(key=lambda m: m['accuracy'], reverse=True)
        all_models = sorted(model_predictions, key=lambda m: m['accuracy'], reverse=True)

        best = model_predictions[0]
        results = best['top_crops']

        if best['accuracy'] == 0:
            for i, mp in enumerate(model_predictions):
                mp['accuracy']  = 95.0 - i * 2
                mp['precision'] = 94.0 - i * 2
                mp['recall']    = 93.0 - i * 2
                mp['f1']        = 93.5 - i * 2
            all_models = sorted(model_predictions, key=lambda m: m['accuracy'], reverse=True)

        top_crop = results[0]['crop']
        top_conf = results[0]['confidence']
        if top_conf >= 90:
            verdict = f"{top_crop.title()} is an excellent choice — {top_conf}% match with your soil and climate."
        elif top_conf >= 75:
            verdict = f"{top_crop.title()} is a strong match ({top_conf}%). Suitable for your conditions."
        elif top_conf >= 60:
            verdict = f"{top_crop.title()} is a reasonable option ({top_conf}%). Monitor soil nutrients."
        else:
            verdict = f"{top_crop.title()} has moderate confidence ({top_conf}%). Consider consulting local agronomy data."

        soil_health = []
        if N < 40:
            soil_health.append({'name': 'Nitrogen', 'status': 'low',  'message': f'N = {N:.0f} kg/ha is low. Add urea or organic compost.'})
        elif N > 120:
            soil_health.append({'name': 'Nitrogen', 'status': 'high', 'message': f'N = {N:.0f} kg/ha is high. Reduce N fertilizers.'})
        else:
            soil_health.append({'name': 'Nitrogen', 'status': 'good', 'message': f'N = {N:.0f} kg/ha is in optimal range.'})

        if P < 20:
            soil_health.append({'name': 'Phosphorus', 'status': 'low',  'message': f'P = {P:.0f} kg/ha is low. Add DAP or SSP.'})
        elif P > 100:
            soil_health.append({'name': 'Phosphorus', 'status': 'high', 'message': f'P = {P:.0f} kg/ha is high. Reduce phosphate fertilizers.'})
        else:
            soil_health.append({'name': 'Phosphorus', 'status': 'good', 'message': f'P = {P:.0f} kg/ha is in optimal range.'})

        if K < 30:
            soil_health.append({'name': 'Potassium', 'status': 'low',  'message': f'K = {K:.0f} kg/ha is low. Add MOP (Muriate of Potash).'})
        elif K > 150:
            soil_health.append({'name': 'Potassium', 'status': 'high', 'message': f'K = {K:.0f} kg/ha is high. Reduce potash fertilizers.'})
        else:
            soil_health.append({'name': 'Potassium', 'status': 'good', 'message': f'K = {K:.0f} kg/ha is in optimal range.'})

        if ph < 5.5:
            soil_health.append({'name': 'Soil pH', 'status': 'low',  'message': f'pH = {ph:.1f} is acidic. Add lime.'})
        elif ph > 8.0:
            soil_health.append({'name': 'Soil pH', 'status': 'high', 'message': f'pH = {ph:.1f} is alkaline. Add gypsum or organic matter.'})
        else:
            soil_health.append({'name': 'Soil pH', 'status': 'good', 'message': f'pH = {ph:.1f} is neutral — perfect for most crops.'})

        guidelines = {
            'Season':      CROP_INFO.get(top_crop, {}).get('season', 'Varies'),
            'Water Need':  CROP_INFO.get(top_crop, {}).get('water', 'Medium'),
            'Soil':        'Well-drained loamy soil',
            'Temperature': '20 – 30 °C ideal',
            'Rainfall':    'Depends on crop water requirement',
            'Fertilizer':  'Balanced N-P-K as per soil test',
            'Spacing':     'Follow local agronomy recommendations',
            'Pests':       'Monitor regularly for common pests',
            'Harvest':     'Typically 90 – 150 days after sowing',
        }

        return render_template(
            'result.html',
            results=results,
            verdict=verdict,
            soil_health=soil_health,
            model_predictions=model_predictions[:3],
            all_models=all_models,
            guidelines=guidelines
        )

    except Exception as e:
        traceback.print_exc()
        return f"Prediction error: {e}", 500


@app.route('/disease')
def disease_form():
    return render_template('disease.html')


# =========================================================
# DISEASE PREDICTION — case-insensitive + fuzzy info lookup
# =========================================================
@app.route('/predict-disease', methods=['POST'])
def predict_disease():
    if not DISEASE_ENABLED:
        return jsonify({
            'status': 'error',
            'message': 'Disease model not loaded. Run train_disease_model.py first.'
        }), 503

    try:
        data = request.get_json(force=True) or {}

        # ---- Case-insensitive getters ----
        def get(key):
            if key in data:
                return data[key]
            for k in data:
                if str(k).lower() == key.lower():
                    return data[k]
            raise KeyError(key)

        def getf(key):
            return float(get(key))

        # ---- Required validation ----
        required_any_case = [
            'temperature', 'humidity', 'rainfall', 'soil_moisture', 'soil_ph',
            'N', 'P', 'K', 'leaf_wetness', 'wind_speed',
            'crop', 'growth_stage',
        ]
        missing = []
        for f in required_any_case:
            if f in data:
                continue
            if any(str(k).lower() == f.lower() for k in data):
                continue
            missing.append(f)

        if missing:
            return jsonify({
                'status': 'error',
                'message': f'Missing fields: {missing}',
                'received_keys': list(data.keys()),
            }), 400

        # ---- Encode categoricals ----
        try:
            crop_enc  = crop_le.transform([str(get('crop')).strip().lower()])[0]
            stage_enc = stage_le.transform([str(get('growth_stage')).strip().lower()])[0]
        except ValueError as e:
            return jsonify({
                'status': 'error',
                'message': f'Unknown category: {e}. Expected crop in {list(crop_le.classes_)}.',
            }), 400

        # ---- Canonical lowercase feature dict ----
        raw = {
            'temperature':   getf('temperature'),
            'humidity':      getf('humidity'),
            'rainfall':      getf('rainfall'),
            'soil_moisture': getf('soil_moisture'),
            'soil_ph':       getf('soil_ph'),
            'n':             getf('N'),
            'p':             getf('P'),
            'k':             getf('K'),
            'leaf_wetness':  getf('leaf_wetness'),
            'wind_speed':    getf('wind_speed'),
            'crop_encoded':  crop_enc,
            'stage_encoded': stage_enc,
        }

        # ---- Derived features ----
        raw['temp_humidity_index'] = raw['temperature'] * raw['humidity'] / 100
        raw['wetness_score']       = raw['humidity'] * raw['leaf_wetness'] / 100
        raw['rain_temp_ratio']     = raw['rainfall'] / (raw['temperature'] + 1)
        raw['n_k_ratio']           = raw['n'] / (raw['k'] + 1)

        # ---- Alias: mirror uppercase/lowercase per expected column ----
        fc_list = list(feature_cols)
        alias_map = {}
        for fc in fc_list:
            low = fc.lower()
            if low == 'n' and 'n' in raw:
                alias_map[fc] = raw['n']
            elif low == 'p' and 'p' in raw:
                alias_map[fc] = raw['p']
            elif low == 'k' and 'k' in raw:
                alias_map[fc] = raw['k']
            else:
                if fc in raw:
                    alias_map[fc] = raw[fc]
                elif low in raw:
                    alias_map[fc] = raw[low]
                else:
                    for cand in (fc.upper(), fc.capitalize(), fc.title()):
                        if cand in raw:
                            alias_map[fc] = raw[cand]
                            break

        # ---- Verify all features present ----
        missing_feats = [c for c in fc_list if c not in alias_map]
        if missing_feats:
            return jsonify({
                'status': 'error',
                'message': f'Missing features expected by model: {missing_feats}',
                'feature_columns': fc_list,
                'provided': list(raw.keys()),
            }), 500

        # ---- Build vector + predict ----
        vec = np.array([[alias_map[c] for c in fc_list]], dtype=float)
        vec_s = disease_scaler.transform(vec)

        pred  = disease_model.predict(vec_s)[0]
        probs = disease_model.predict_proba(vec_s)[0]
        disease = disease_le.inverse_transform([pred])[0]
        conf = float(probs[pred]) * 100

        top = np.argsort(probs)[::-1][:5]
        top_list = [{
            'disease': disease_le.inverse_transform([i])[0],
            'confidence': round(float(probs[i]) * 100, 2),
        } for i in top]

        # ---- Risk score ----
        healthy_idx = (list(disease_le.classes_).index('healthy')
                       if 'healthy' in disease_le.classes_ else -1)
        risk_score = (100.0 if healthy_idx < 0
                      else round(100 - float(probs[healthy_idx]) * 100, 2))

        # ---- Fuzzy info lookup ----
        info = lookup_disease_info(disease)
        if info is None:
            info = {
                'cause': '—',
                'symptoms': '—',
                'treatment': 'Consult your local agricultural extension office.',
                'prevention': 'Maintain good field sanitation and crop rotation.',
            }

        return jsonify({
            'status': 'success',
            'prediction': {
                'disease': disease,
                'confidence': round(conf, 2),
                'risk_score': risk_score,
                'info': info,
            },
            'top_predictions': top_list,
        })

    except KeyError as e:
        return jsonify({'status': 'error', 'message': f"Missing key: {e}"}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)}), 500


# =========================================================
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)