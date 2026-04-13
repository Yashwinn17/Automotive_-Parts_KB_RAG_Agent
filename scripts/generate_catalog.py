"""
Generate a realistic 10K+ automotive parts catalog for ingestion testing.
Run: python scripts/generate_catalog.py
Output: data/parts_catalog.csv
"""

import csv
import random
import uuid
from pathlib import Path

MAKES_MODELS = {
    "Honda":   ["Civic", "Accord", "CR-V", "Pilot", "Odyssey", "HR-V", "Fit"],
    "Toyota":  ["Camry", "Corolla", "RAV4", "Highlander", "Tacoma", "Tundra", "Prius"],
    "Ford":    ["F-150", "Mustang", "Explorer", "Escape", "Edge", "Fusion", "Ranger"],
    "Chevrolet": ["Silverado", "Equinox", "Malibu", "Traverse", "Blazer", "Colorado", "Camaro"],
    "BMW":     ["3 Series", "5 Series", "X3", "X5", "7 Series", "M3", "X1"],
    "Mercedes-Benz": ["C-Class", "E-Class", "GLC", "GLE", "A-Class", "S-Class", "CLA"],
    "Nissan":  ["Altima", "Rogue", "Pathfinder", "Murano", "Frontier", "Sentra", "Maxima"],
    "Subaru":  ["Outback", "Forester", "Impreza", "Crosstrek", "Legacy", "Ascent", "WRX"],
    "Volkswagen": ["Jetta", "Passat", "Tiguan", "Atlas", "Golf", "GTI", "Taos"],
    "Hyundai": ["Elantra", "Tucson", "Santa Fe", "Sonata", "Kona", "Palisade", "Accent"],
    "Kia":     ["Sorento", "Sportage", "Telluride", "Forte", "Soul", "Stinger", "Carnival"],
    "Jeep":    ["Wrangler", "Grand Cherokee", "Cherokee", "Compass", "Renegade", "Gladiator"],
    "Ram":     ["1500", "2500", "3500", "ProMaster"],
    "Dodge":   ["Charger", "Challenger", "Durango", "Journey"],
    "Lexus":   ["RX", "ES", "NX", "IS", "GX", "UX", "LS"],
}

YEARS = list(range(2010, 2025))

PARTS = [
    ("Brake Pads",       "Brakes",      "Disc Brakes",  (12, 80),   "OEM-BP"),
    ("Brake Rotors",     "Brakes",      "Disc Brakes",  (25, 150),  "OEM-BR"),
    ("Brake Calipers",   "Brakes",      "Disc Brakes",  (45, 220),  "OEM-BC"),
    ("Brake Drums",      "Brakes",      "Drum Brakes",  (30, 120),  "OEM-BD"),
    ("Brake Shoes",      "Brakes",      "Drum Brakes",  (15, 60),   "OEM-BS"),
    ("Brake Lines",      "Brakes",      "Hydraulics",   (8, 45),    "OEM-BL"),
    ("Master Cylinder",  "Brakes",      "Hydraulics",   (40, 180),  "OEM-MC"),
    ("Oil Filter",       "Filters",     "Engine",       (5, 25),    "OEM-OF"),
    ("Air Filter",       "Filters",     "Engine",       (8, 40),    "OEM-AF"),
    ("Cabin Air Filter", "Filters",     "HVAC",         (10, 35),   "OEM-CF"),
    ("Fuel Filter",      "Filters",     "Fuel System",  (12, 55),   "OEM-FF"),
    ("Transmission Filter", "Filters",  "Transmission", (15, 70),   "OEM-TF"),
    ("Shock Absorbers",  "Suspension",  "Struts",       (35, 200),  "OEM-SA"),
    ("Strut Assembly",   "Suspension",  "Struts",       (60, 280),  "OEM-ST"),
    ("Control Arms",     "Suspension",  "Linkage",      (45, 250),  "OEM-CA"),
    ("Ball Joints",      "Suspension",  "Linkage",      (20, 110),  "OEM-BJ"),
    ("Sway Bar Links",   "Suspension",  "Linkage",      (12, 55),   "OEM-SB"),
    ("Tie Rod Ends",     "Suspension",  "Steering",     (15, 80),   "OEM-TR"),
    ("Wheel Bearings",   "Suspension",  "Hubs",         (30, 150),  "OEM-WB"),
    ("Spark Plugs",      "Engine",      "Ignition",     (3, 20),    "OEM-SP"),
    ("Ignition Coils",   "Engine",      "Ignition",     (20, 100),  "OEM-IC"),
    ("Oxygen Sensor",    "Engine",      "Sensors",      (25, 120),  "OEM-OS"),
    ("Mass Airflow Sensor", "Engine",   "Sensors",      (40, 200),  "OEM-MA"),
    ("Throttle Body",    "Engine",      "Fuel System",  (60, 300),  "OEM-TB"),
    ("Timing Belt Kit",  "Engine",      "Timing",       (35, 180),  "OEM-TBK"),
    ("Timing Chain Kit", "Engine",      "Timing",       (80, 400),  "OEM-TCK"),
    ("Water Pump",       "Engine",      "Cooling",      (25, 130),  "OEM-WP"),
    ("Thermostat",       "Engine",      "Cooling",      (8, 35),    "OEM-TS"),
    ("Radiator",         "Engine",      "Cooling",      (80, 400),  "OEM-RA"),
    ("Alternator",       "Electrical",  "Charging",     (80, 350),  "OEM-AL"),
    ("Starter Motor",    "Electrical",  "Starting",     (60, 280),  "OEM-SM"),
    ("Battery",          "Electrical",  "Power",        (80, 250),  "OEM-BAT"),
    ("Serpentine Belt",  "Engine",      "Drive",        (10, 45),   "OEM-SBT"),
    ("CV Axle",          "Drivetrain",  "Axles",        (50, 220),  "OEM-CVA"),
    ("Catalytic Converter", "Exhaust",  "Emissions",    (120, 600), "OEM-CC"),
    ("Muffler",          "Exhaust",     "Exhaust",      (40, 200),  "OEM-MF"),
    ("PCV Valve",        "Engine",      "Ventilation",  (5, 30),    "OEM-PCV"),
    ("EGR Valve",        "Engine",      "Emissions",    (30, 180),  "OEM-EGR"),
    ("Fuel Injectors",   "Fuel System", "Injection",    (25, 150),  "OEM-FI"),
    ("Fuel Pump",        "Fuel System", "Delivery",     (40, 200),  "OEM-FP"),
]

BRANDS_AFMKT = ["Bosch", "Monroe", "Moog", "Gates", "Dorman", "Standard", "Denso",
                "NGK", "Delphi", "TRW", "Continental", "Wagner", "Raybestos",
                "KYB", "Gabriel", "Beck/Arnley", "Cardone", "Spectra Premium"]
BRANDS_OEM   = ["ACDelco", "Motorcraft", "Mopar", "Genuine", "OEM Spec"]
CONDITIONS   = ["New", "New", "New", "New", "Remanufactured", "Remanufactured", "OEM Surplus"]

_DEFAULT_DESC = (
    "{cond} {brand} {part} for {year} {make} {model}. "
    "Direct OE replacement. Quality-tested, ready to install."
)


def gen_oem(prefix, make, year, idx):
    make_code = make.upper()[:3].replace("-", "").replace(" ", "")
    return f"{prefix}-{make_code}-{year}-{idx:05d}"


def build_catalog(n=10500):
    rows = []
    makes = list(MAKES_MODELS.keys())
    for i in range(n):
        part_name, category, sub_cat, price_range, oem_prefix = random.choice(PARTS)
        make  = random.choice(makes)
        model = random.choice(MAKES_MODELS[make])
        year  = random.choice(YEARS)
        cond  = random.choice(CONDITIONS)
        brand = random.choice(BRANDS_OEM if "reman" in cond.lower() else BRANDS_AFMKT)
        price = round(random.uniform(*price_range), 2)
        desc  = _DEFAULT_DESC.format(
            cond=cond.lower(), brand=brand, part=part_name.lower(),
            year=year, make=make, model=model
        )
        rows.append({
            "part_id":      str(uuid.uuid4()),
            "part_name":    part_name,
            "category":     category,
            "sub_category": sub_cat,
            "brand":        brand,
            "condition":    cond,
            "make":         make,
            "model":        model,
            "year":         year,
            "price":        price,
            "oem_number":   gen_oem(oem_prefix, make, year, i),
            "in_stock":     random.choice([True, True, True, False]),
            "description":  desc,
        })
    return rows


def seed_demo_rows():
    """Guarantee >= 15 Honda 2020 Civic Brake Pads under $40 for demo queries."""
    brands = ["Bosch", "Wagner", "Raybestos", "Monroe", "Moog",
              "Continental", "TRW", "Delphi", "Standard", "NGK",
              "Gates", "Cardone", "Dorman", "Beck/Arnley", "KYB"]
    rows = []
    for i, brand in enumerate(brands):
        price = round(random.uniform(15, 39), 2)
        rows.append({
            "part_id":      str(uuid.uuid4()),
            "part_name":    "Brake Pads",
            "category":     "Brakes",
            "sub_category": "Disc Brakes",
            "brand":        brand,
            "condition":    "New",
            "make":         "Honda",
            "model":        "Civic",
            "year":         2020,
            "price":        price,
            "oem_number":   gen_oem("OEM-BP", "Honda", 2020, 90000 + i),
            "in_stock":     True,
            "description": (
                f"New {brand} brake pads for 2020 Honda Civic. "
                "Low-dust ceramic compound, hardware kit included. Direct OE replacement."
            ),
        })
    return rows


def main():
    Path("data").mkdir(exist_ok=True)
    rows = build_catalog(10500)
    rows.extend(seed_demo_rows())
    random.shuffle(rows)

    out = Path("data/parts_catalog.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"✅  Generated {len(rows):,} rows → {out}")
    honda_2020 = [r for r in rows if r["make"] == "Honda" and r["year"] == 2020]
    brake_pads = [r for r in honda_2020 if r["part_name"] == "Brake Pads"]
    cheap      = [r for r in brake_pads if float(r["price"]) <= 40]
    print(f"   Honda 2020 brake pads <= $40: {len(cheap)} rows (metadata filter demo)")
    print(f"   Total catalog size: {len(rows):,} rows")


if __name__ == "__main__":
    main()
