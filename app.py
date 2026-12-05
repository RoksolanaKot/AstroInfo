
import re
import json
import time
import threading
from datetime import date

import pandas as pd
import numpy as np
import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit.components.v1 as components

MPC_API = "https://data.minorplanetcenter.net/api/list"
MPC_OBSERVATIONS_API = "https://data.minorplanetcenter.net/api/get-obs"
MPC_OBSERVATORY_CODES_API = "https://data.minorplanetcenter.net/api/obscodes"
JPL_QUERY_API = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"

MPC_PAGE_SIZE = 50000
JPL_PAGE_SIZE = 50000

#Czas na nawiązanie połączenia, czas oczekiwania na odp (w sek)
REQUEST_TIMEOUT = (10, 60)
CACHE_TTL = 24 * 60 * 60

#Limit MPC do 5 zapytań/s - odstęp 0.25s i lock 
MPC_REQUEST_INTERVAL = 0.25
_MPC_REQUEST_LOCK = threading.Lock()
_MPC_LAST_REQUEST_TIME = 0.0

MONTHS = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

#Kody półmiesięcy w MPC format (1-15, 16-31)
MPC_CODES = {
    1: ("A", "B"),
    2: ("C", "D"),
    3: ("E", "F"),
    4: ("G", "H"),
    5: ("J", "K"),
    6: ("L", "M"),
    7: ("N", "O"),
    8: ("P", "Q"),
    9: ("R", "S"),
    10: ("T", "U"),
    11: ("V", "W"),
    12: ("X", "Y")
}


#klasy obiektów w MPC List API
MPC_CLASSES = {
    "Near-Earth Objects (NEOs)": "neos",
    "Atiras": "atiras",
    "Atens": "atens",
    "Apollos": "apollos",
    "Amors": "amors",
    "Inner Solar System — Other": "inner-others",
    "Mars Crossers": "mars-crossers",
    "Main Belt": "main-belters",
    "Jupiter Trojans": "jovian-trojans",
    "Distant Objects / Outer Solar System": "outers",
    "Trans-Neptunian Objects (TNOs)": "tnos",
    "Hyperbolic Objects": "hyperbolics",
    "Parabolic Objects": "parabolics",
    "Unbound Objects": "unbounded"
}

#grupy niedostępne w MPC List API - JPL SBDB (CEN), Hil, Hun i Pho - elementy orbitalne
ORBITAL_GROUPS = {
    "Hildas (3:2 resonance candidates)": "hildas",
    "Hungarias (orbital candidates)": "hungarias",
    "Phocaeas (orbital candidates)": "phocaeas",
    "Centaurs": "centaurs"
}

ORBIT_FIELDS = ["q", "Q", "H", "a", "e", "i"]
ORBIT_3D_FIELDS = ["Omega", "omega"]

FIELD_LABELS = {
    "q": "Perihelion distance q [AU]",
    "Q": "Aphelion distance Q [AU]",
    "H": "Absolute magnitude H [mag]",
    "a": "Semi-major axis a [AU]",
    "e": "Eccentricity e",
    "i": "Inclination i [°]"
}

HISTOGRAM_BIN_WIDTHS = {
    "q": 5.0,
    "Q": 10.0,
    "H": 1.0,
    "a": 5.0,
    "e": 0.05,
    "i": 5.0
}


st.set_page_config(
    page_title="AstroInfo",
    page_icon="🪐",
    layout="wide",
    initial_sidebar_state="expanded"
)

#dark mode

st.markdown("""
<style>

.stApp {
    background-color: #080d1b;
    color: #e8eefc;
}

[data-testid="stSidebar"] {
    background-color: #101a30;
}

h1, h2, h3, h4 {
    color: #ffffff !important;
}

[data-testid="stMetric"] {
    background-color: #142440;
    border: 1px solid #26385d;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stMetricLabel"] {
    color: #9db2d6;
}

[data-testid="stMetricValue"] {
    color: #7dd3fc;
}

.stProgress > div > div > div > div {
    background-color: #38bdf8;
}

.small-info {
    color: #9db2d6;
    font-size: 0.85rem;
}


.rocket-animation {
    display: flex;
    align-items: center;
    justify-content: center;
    height: 42px;
    position: relative;
    overflow: hidden;
}

.rocket {
    display: inline-block;
    font-size: 27px;
    animation: rocket-flight 1.4s ease-in-out infinite;
    filter: drop-shadow(0 0 5px rgba(56, 189, 248, 0.6));
}

@keyframes rocket-flight {
    0% {
        transform: translateY(4px) rotate(-8deg);
    }

    50% {
        transform: translateY(-5px) rotate(-8deg);
    }

    100% {
        transform: translateY(4px) rotate(-8deg);
    }
}


</style>
""", unsafe_allow_html=True)

#interaktywność wykresów

PLOTLY_CONFIG = {
    "scrollZoom": True,
    "displayModeBar": True,
    "displaylogo": False,
    "responsive": True,
    "doubleClick": "reset",
    #eksport JS w przeglądarce - zachowanie kąta i zoom
    "toImageButtonOptions": {
        "format": "png",
        "filename": "AstroInfo_chart",
        "width": 1800,
        "height": 1200,
        "scale": 2
    },
    "modeBarButtonsToRemove": [
        "zoom2d",
        "zoomOut2d",
        "autoScale2d",
        "select2d",
        "lasso2d"
    ]
}

def render_3d_orbit_with_export(
    fig,
    filename,
    height=740,
    export_width=1800,
    export_height=1400,
    export_scale=2
):
    """Render orbity 3D do PNG"""

    safe_filename = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        str(filename)
    )

    config = {
        **PLOTLY_CONFIG,
        "displayModeBar": True,
        "responsive": True,
        "toImageButtonOptions": {
            "format": "png",
            "filename": safe_filename,
            "width": export_width,
            "height": export_height,
            "scale": export_scale
        }
    }

    plot_html = pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs="cdn",
        config=config,
        default_width="100%",
        default_height=f"{height - 55}px"
    )

    #wybór losowego ID do kontenera <div> - przycisk eksport 
    match = re.search(
        r'<div id="([^"]+)" class="plotly-graph-div"',
        plot_html
    )

    if not match:
        st.error("Could not initialise the 3D orbit visualisation.")
        return

    graph_id = match.group(1)
    button_id = f"astroinfo_export_{safe_filename}"

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <style>
            html, body {{
                margin: 0;
                padding: 0;
                background: transparent;
                overflow: hidden;
                font-family: Arial, sans-serif;
            }}

            .export-bar {{
                height: 48px;
                display: flex;
                align-items: center;
                justify-content: flex-end;
                padding: 4px 8px;
                box-sizing: border-box;
            }}

            .export-button {{
                background: #142440;
                color: #e8eefc;
                border: 1px solid #385477;
                border-radius: 7px;
                padding: 8px 14px;
                font-size: 13px;
                font-weight: 600;
                cursor: pointer;
            }}

            .export-button:hover {{
                background: #20395e;
                border-color: #5dc219;
            }}

            .export-button:disabled {{
                opacity: 0.6;
                cursor: wait;
            }}
        </style>
    </head>

    <body>

        <div class="export-bar">
            <button
                id="{button_id}"
                class="export-button"
                type="button"
            >
                Download current 3D view as PNG
            </button>
        </div>

        {plot_html}

        <script>
        (function() {{

            const button = document.getElementById("{button_id}");
            const graph = document.getElementById("{graph_id}");

            if (!button || !graph) return;

            button.addEventListener("click", async function() {{

                button.disabled = true;
                button.textContent = "Preparing PNG...";

                try {{

                    //oczekiwanie (do rendera najnowszego kąta orbit 3D przed zapisem)
                    await new Promise(resolve => {{
                        requestAnimationFrame(() => {{
                            requestAnimationFrame(resolve);
                        }});
                    }});

                    await Plotly.downloadImage(graph, {{
                        format: "png",
                        filename: {json.dumps(safe_filename)},
                        width: {int(export_width)},
                        height: {int(export_height)},
                        scale: {int(export_scale)}
                    }});

                    button.textContent = "PNG downloaded";

                }} catch (error) {{

                    console.error("AstroInfo PNG export error:", error);
                    button.textContent = "Export failed";

                }}

                setTimeout(() => {{
                    button.textContent = "Download current 3D view as PNG";
                    button.disabled = false;
                }}, 2000);

            }});

        }})();
        </script>

    </body>
    </html>
    """

    components.html(
        html,
        height=height,
        scrolling=False
    )

def apply_zoom_limits(
    fig,
    x_min,
    x_max,
    y_min,
    y_max
):
    """blokowanie powiększania i przesuwania (poza początkowy zakres osi)"""

    fig.update_xaxes(
        minallowed=x_min,
        maxallowed=x_max,
        fixedrange=False
    )

    fig.update_yaxes(
        minallowed=y_min,
        maxallowed=y_max,
        fixedrange=False
    )

    return fig

#zapytania HTTP

def request_json(url, params):

    try:
        response = requests.get(
            url,
            params=params,
            timeout=REQUEST_TIMEOUT,
            headers={
                "User-Agent": "AstroInfo/2.0"
            }
        )

        response.raise_for_status()

        data = response.json()

        if not isinstance(data, dict):
            raise RuntimeError(
                "The API returned an unexpected data format."
            )

        if "error" in data:
            raise RuntimeError(str(data["error"]))

        return data

    except requests.Timeout as error:
        raise RuntimeError(
            "The API request timed out."
        ) from error

    except requests.RequestException as error:
        raise RuntimeError(
            f"API connection error: {error}"
        ) from error

    except ValueError as error:
        raise RuntimeError(
            "Failed to parse the JSON response."
        ) from error


def request_mpc_json(payload):
    #wymóg API MPC - wysłanie JSON jako get, a nie url

    try:
        pace_mpc_api_requests()
        response = requests.get(
            MPC_API,
            json=payload,
            timeout=REQUEST_TIMEOUT,
            headers={
                "User-Agent": "AstroInfo/2.0",
                "Accept": "application/json"
            }
        )

        response.raise_for_status()

        data = response.json()

        if not isinstance(data, (dict, list)):
            raise RuntimeError(
                "The MPC API returned an unexpected data format."
            )

        if isinstance(data, dict) and "error" in data:
            raise RuntimeError(str(data["error"]))

        return data

    except requests.Timeout as error:
        raise RuntimeError(
            "The MPC API request timed out."
        ) from error

    except requests.RequestException as error:
        raise RuntimeError(
            f"MPC API connection error: {error}"
        ) from error

    except ValueError as error:
        raise RuntimeError(
            "Failed to parse the JSON response from the MPC API."
        ) from error


#MPC - obserwacje odkrywcze i observatory codes

def pace_mpc_api_requests():
    """limit MPC API do 5 zapytań/sek"""
    global _MPC_LAST_REQUEST_TIME
    with _MPC_REQUEST_LOCK:
        now = time.monotonic()
        wait = MPC_REQUEST_INTERVAL - (now - _MPC_LAST_REQUEST_TIME)
        if wait > 0:
            time.sleep(wait)
        _MPC_LAST_REQUEST_TIME = time.monotonic()


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def get_mpc_discovery_observation(designation, fallback_designation=None):
    """download inicjującej obs - najpierw ADES_DF (disc), fallback na obs80"""
    #najpierw provisional, potem permanent design
    candidates = [str(designation).strip()]
    if fallback_designation is not None:
        fallback = str(fallback_designation).strip()
        if fallback and fallback not in candidates:
            candidates.append(fallback)

    last_error = None
    had_successful_response = False

    def is_discovery_flag(value):
        if isinstance(value, bool):
            return value
        if value is None:
            return False
        if isinstance(value, (int, float)):
            return value == 1
        return str(value).strip().lower() in {
            "1", "1.0", "true", "t", "yes", "y", "*"
        }

    def extract_from_obs80(obs80_data):
        """pobieranie - obserwacja odkrywcza z OBS80"""
        if isinstance(obs80_data, str):
            observation_lines = obs80_data.splitlines()
        elif isinstance(obs80_data, list):
            observation_lines = [
                str(line) for line in obs80_data if line is not None
            ]
        else:
            observation_lines = []

        for line in observation_lines:
            #kolumna 13 - discovery asterisk, 16-32 czas, 78-80 obs code
            line = line.rstrip("\r\n")
            if len(line) < 80 or line[12:13] != "*":
                continue

            observatory_code = line[77:80].strip()
            if not observatory_code:
                continue

            observation_time = line[15:32].strip()
            return {
                "obscode": observatory_code,
                "obstime": observation_time
            }

        return None

    for candidate in candidates:
        payload = None
        for attempt in range(3):
            try:
                pace_mpc_api_requests()
                response = requests.get(
                    MPC_OBSERVATIONS_API,
                    json={
                        "desigs": [candidate],
                        "output_format": ["ADES_DF", "OBS80"]
                    },
                    timeout=REQUEST_TIMEOUT,
                    headers={
                        "User-Agent": "AstroInfo/2.0",
                        "Accept": "application/json"
                    }
                )
                response.raise_for_status()
                payload = response.json()
                had_successful_response = True
                break
            except (requests.RequestException, ValueError) as error:
                last_error = error
                if attempt < 2:
                    retry_after = 0.0
                    error_response = getattr(error, "response", None)
                    if error_response is not None:
                        try:
                            retry_after = float(
                                error_response.headers.get("Retry-After", 0) or 0
                            )
                        except (TypeError, ValueError):
                            retry_after = 0.0
                    time.sleep(max(1.0 * (attempt + 1), retry_after))

        if payload is None:
            continue

        if isinstance(payload, dict) and payload.get("error"):
            last_error = RuntimeError(str(payload["error"]))
            continue

        if not isinstance(payload, list) or not payload:
            continue

        result = payload[0]
        if not isinstance(result, dict):
            continue

        observations = result.get("ADES_DF", [])
        if isinstance(observations, list):
            discovery_rows = [
                observation for observation in observations
                if isinstance(observation, dict)
                and is_discovery_flag(observation.get("disc"))
                and str(observation.get("stn") or "").strip()
            ]

            if discovery_rows:
                #tylko jeden rekord z API (planetoida = 1 discovery)
                observation = discovery_rows[0]
                return {
                    "designation": str(designation),
                    "obscode": str(observation.get("stn")).strip(),
                    "obstime": str(
                        observation.get("obsTime")
                        or observation.get("obstime")
                        or ""
                    )
                }

        obs80_record = extract_from_obs80(result.get("OBS80"))
        if obs80_record is not None:
            return {
                "designation": str(designation),
                "obscode": obs80_record["obscode"],
                "obstime": obs80_record["obstime"]
            }

    if not had_successful_response and last_error is not None:
        raise RuntimeError(
            f"MPC discovery-observation query failed for {designation}: {last_error}"
        ) from last_error

    return None


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def get_mpc_observatory_codes():
    """pobieranie listy MPC observatories (obs codes)"""
    pace_mpc_api_requests()
    response = requests.get(
        MPC_OBSERVATORY_CODES_API,
        json={},
        timeout=REQUEST_TIMEOUT,
        headers={
            "User-Agent": "AstroInfo/2.0",
            "Accept": "application/json"
        }
    )
    response.raise_for_status()
    data = response.json()

    if not isinstance(data, dict):
        raise RuntimeError("The MPC Observatory Codes API returned an unexpected format.")

    return data


def get_month_observatory_discoveries(month_df, progress=None, status=None):
    """ranking obserwatoriów (odkrycia w danym miesiącu) - liczenie po obs codes"""
    if month_df.empty or "designation" not in month_df.columns:
        return pd.DataFrame(), 0, 0

    designation_to_permid = {}
    for _, row in month_df.iterrows():
        designation = normalize_designation(row.get("designation"))
        permid = str(row.get("permid") or "").strip()
        if designation:
            designation_to_permid[designation] = permid if permid.isdigit() else None

    designations = list(dict.fromkeys(
        normalize_designation(value)
        for value in month_df["designation"].dropna().tolist()
        if normalize_designation(value)
    ))

    discovery_records = []
    failed_requests = 0

    total = len(designations)
    for index, designation in enumerate(designations, start=1):
        try:
            record = get_mpc_discovery_observation(
                designation,
                designation_to_permid.get(designation)
            )
            if record:
                discovery_records.append(record)
        except (requests.RequestException, ValueError, RuntimeError, KeyError, TypeError):
            failed_requests += 1

        if progress is not None and (index % 10 == 0 or index == total):
            progress.progress(
                index / max(total, 1),
                text=f"Checking MPC discovery records: {index:,}/{total:,}"
            )

        if status is not None and (index % 50 == 0 or index == total):
            status.info(
                f"MPC discovery observations checked: {index:,}/{total:,} | "
                f"usable discovery records: {len(discovery_records):,} | "
                f"requests failed after retries: {failed_requests:,}"
            )

    if not discovery_records:
        return pd.DataFrame(), failed_requests, total

    observatories = get_mpc_observatory_codes()
    rows = []
    for record in discovery_records:
        code = record["obscode"]
        metadata = observatories.get(code, {}) if isinstance(observatories, dict) else {}
        if not isinstance(metadata, dict):
            metadata = {}
        rows.append({
            "designation": record["designation"],
            "MPC code": code,
            "Observatory": (
                metadata.get("name_utf8")
                or metadata.get("name")
                or metadata.get("short_name")
                or f"Unknown observatory ({code})"
            ),
            "Discovery observation time": record["obstime"]
        })

    details = pd.DataFrame(rows).drop_duplicates(
        subset=["designation"], keep="first"
    )

    ranking = (
        details.groupby(["MPC code", "Observatory"], as_index=False)
        .agg(Discoveries=("designation", "nunique"))
        .sort_values(["Discoveries", "Observatory"], ascending=[False, True])
        .reset_index(drop=True)
    )

    return ranking, failed_requests, total

#funkcje pomocnicze

def to_float(value):

    if isinstance(value, dict):
        value = value.get("value")

    if value is None or value == "":
        return None

    try:
        result = float(value)

        if pd.isna(result):
            return None

        return result

    except (TypeError, ValueError):
        return None


def normalize_designation(value):

    if value is None:
        return ""

    value = str(value).strip().upper()
    value = re.sub(r"\s+", " ", value)

    return value


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def get_mpc_identifier_record(identifier):
    """Pobieranie primary i secondary design dla id z MPC"""
    identifier = str(identifier or "").strip()
    if not identifier:
        return None

    try:
        pace_mpc_api_requests()
        response = requests.get(
            "https://data.minorplanetcenter.net/api/query-identifier",
            json={"ids": [identifier]},
            timeout=REQUEST_TIMEOUT,
            headers={
                "User-Agent": "AstroInfo/2.0",
                "Accept": "application/json"
            }
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError):
        return None

    if not isinstance(payload, dict):
        return None

    record = payload.get(identifier)
    if not isinstance(record, dict):
        #API zmienia czasem wielkość liter i spacje w kluczu
        record = next(
            (value for key, value in payload.items()
             if normalize_designation(key) == normalize_designation(identifier)
             and isinstance(value, dict)),
            None
        )

    if not isinstance(record, dict) or not record.get("found"):
        return None
    return record


def designation_matches_month(designation, year, month):
    """czy jest provisional design w danym miesiącu"""
    designation = normalize_designation(designation)
    return any(
        designation_matches(designation, int(year), code)
        for code in MPC_CODES[int(month)]
    )


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def get_jpl_object_by_designation(designation):
    """pobieranie danych z JPL API po designation z MPC"""
    designation = normalize_designation(designation)
    if not designation:
        return None

    try:
        payload = request_json(
            "https://ssd-api.jpl.nasa.gov/sbdb.api",
            {
                "sstr": designation,
                "alt-des": "1",
                "phys-par": "1",
                "full-prec": "1"
            }
        )
    except Exception:
        return None

    obj = payload.get("object") or {}
    orbit = payload.get("orbit") or {}
    if not isinstance(obj, dict) or not isinstance(orbit, dict):
        return None

    elements = {
        str(element.get("name")): element.get("value")
        for element in orbit.get("elements", [])
        if isinstance(element, dict)
    }
    physical = {
        str(parameter.get("name")): parameter.get("value")
        for parameter in payload.get("phys_par", [])
        if isinstance(parameter, dict)
    }

    def numeric(value):
        return to_float(value)

    primary = normalize_designation(obj.get("des"))
    if not primary:
        return None

    permid = primary if primary.isdigit() else None
    orbit_class = obj.get("orbit_class") or {}
    if isinstance(orbit_class, dict):
        jpl_class = orbit_class.get("code")
    else:
        jpl_class = None

    q = numeric(elements.get("q"))
    Q = numeric(elements.get("ad"))
    H = numeric(physical.get("H", elements.get("H")))
    a = numeric(elements.get("a"))
    e = numeric(elements.get("e"))
    inc = numeric(elements.get("i"))
    node = numeric(elements.get("om"))
    arg_peri = numeric(elements.get("w"))
    epoch = numeric(orbit.get("epoch"))

    return {
        "designation": primary,
        "name": obj.get("shortname") or obj.get("fullname"),
        "permid": permid,
        "epoch": epoch,
        "_profile_q": q,
        "_profile_Q": Q,
        "_profile_H": H,
        "_profile_a": a,
        "_profile_e": e,
        "_profile_i": inc,
        "_profile_Omega": node,
        "_profile_omega": arg_peri,
        "jpl_class": jpl_class,
        "Omega": node,
        "omega": arg_peri,
        "q": q,
        "Q": Q,
        "H": H,
        "a": a,
        "e": e,
        "i": inc,
        "jpl_match": True,
        "source": "JPL"
    }


def get_secondary_month_search_result(search_term, year, month):
    """dopasuj obiekt po primary design gdy secondary design pasuje do wybranego miesiąca"""
    identifier = get_mpc_identifier_record(search_term)
    if not identifier:
        return None

    secondary = identifier.get("unpacked_secondary_provisional_designations") or []
    matching_secondary = [
        normalize_designation(value)
        for value in secondary
        if designation_matches_month(value, year, month)
    ]
    if not matching_secondary:
        return None

    primary = normalize_designation(
        identifier.get("unpacked_primary_provisional_designation")
    )
    if not primary:
        return None

    row = get_jpl_object_by_designation(primary)
    if row is None:
        return None

    #JPL używa domyslnie number, a AstroInfo primary design i number (permid) traktuje osobno
    row["designation"] = primary
    row["permid"] = str(identifier.get("permid") or row.get("permid") or "") or None
    row["name"] = identifier.get("name") or row.get("name")
    row["secondary_designations"] = ", ".join(matching_secondary)
    return row


def get_display_designation(row):
    """zwraca permid (gdy obiekt ma number), a gdy nie to provisional design"""
    permid = row.get("permid") if hasattr(row, "get") else None
    if permid is not None and not pd.isna(permid):
        permid = str(permid).strip()
        if permid.endswith(".0") and permid[:-2].isdigit():
            permid = permid[:-2]
        if permid.isdigit():
            return f"({permid})"

    designation = row.get("designation", "") if hasattr(row, "get") else ""
    return str(designation).strip()


def _normalise_display_identifier(value):
    """ujednolicenie id (porównanie name i design)"""
    value = re.sub(r"\s+", " ", str(value or "").strip()).upper()
    return value.strip("()[]{} ")


def get_display_object_label(row):
    
    """zwraca design i name (tylko gdy name nie jest powtórzonym provisional design z MPC)"""
    designation = get_display_designation(row)
    name = row.get("name") if hasattr(row, "get") else None

    if name is None or pd.isna(name) or not str(name).strip():
        return designation

    name = str(name).strip()
    if _normalise_display_identifier(name) == _normalise_display_identifier(designation):
        return designation

    return f"{designation} - {name}"


def get_mpc_designation(item):

    return normalize_designation(
        item.get("unpacked_primary_provisional_designation")
    )


def mpc_year_prefix(year):
    """Return the unpacked MPC year prefix used in primary provisional designations.

    Since 1925, MPC designations use the four-digit year (e.g. 2026 AA).
    For 1800-1924, MPC uses the retrospective A-prefix format
    (e.g. 1801 -> A801, 1908 -> A908, 1924 -> A924).
    """
    year = int(year)
    if 1800 <= year < 1925:
        return f"A{year % 1000:03d}"
    return str(year)


def designation_matches(designation, year, code):

    designation = normalize_designation(designation)
    year_prefix = re.escape(mpc_year_prefix(year))
    pattern = rf"^{year_prefix}\s+{re.escape(str(code).upper())}"

    return bool(re.match(pattern, designation))

#sortowanie oznaczeń MPC (chronologia)

def mpc_chronological_sort_key(value):
    """Chronological sort for modern YYYY and historical AYYY MPC designations."""


    designation = normalize_designation(value)

    match = re.fullmatch(
        r"(?:(\d{4})|A(\d{3}))\s+([A-HJ-Y])([A-HJ-Z])(\d*)",
        designation
    )

    if not match:
        return (1, designation)

    # A-prefix designations encode years 1800-1924: A801 = 1801, A924 = 1924.
    year = int(match.group(1)) if match.group(1) else 1000 + int(match.group(2))
    half_month = match.group(3)
    cycle_letter = match.group(4)
    cycle_number = int(match.group(5) or 0)

    half_month_order = "ABCDEFGHJKLMNOPQRSTUVWXY"
    cycle_letter_order = "ABCDEFGHJKLMNOPQRSTUVWXYZ"

    return (
        0,
        year,
        half_month_order.index(half_month),
        cycle_number,
        cycle_letter_order.index(cycle_letter)
    )


def nested_value(data, aliases):

    if isinstance(data, dict):

        for alias in aliases:

            if alias in data:

                result = to_float(data[alias])

                if result is not None:
                    return result

        for value in data.values():

            result = nested_value(value, aliases)

            if result is not None:
                return result

    elif isinstance(data, list):

        for item in data:

            result = nested_value(item, aliases)

            if result is not None:
                return result

    return None


#odczyt elelmentów orbitalnych

def extract_mpc_orbit(item):

    orbit = item.get("orbital_parameters") or {}

    return {
        "q": nested_value(
            orbit,
            ["q", "perihelion", "perihelion_distance"]
        ),

        "Q": nested_value(
            orbit,
            ["Q", "ad", "aphelion", "aphelion_distance"]
        ),

        "H": nested_value(
            orbit,
            ["H", "absolute_magnitude"]
        ),

        "a": nested_value(
            orbit,
            ["a", "semimajor_axis", "semi_major_axis"]
        ),

        "e": nested_value(
            orbit,
            ["e", "eccentricity"]
        ),

        "i": nested_value(
            orbit,
            ["i", "inclination"]
        )
    }


#pobieranie wyników z MPC API

@st.cache_data(
    ttl=CACHE_TTL,
    show_spinner=False
)
def get_mpc_page(year, code, offset, list_name="minor-planets"):

    params = {
        "list": list_name,
        "like": f"{mpc_year_prefix(year)} {code}%",
        "limit": MPC_PAGE_SIZE,
        "offset": offset,
        "order": "ASC",
        "get_orbital_parameters": True
    }

    data = request_mpc_json(params)

    items = data.get("items")

    if not isinstance(items, list):
        raise RuntimeError(
            "The MPC API did not return an object list in the 'items' field."
        )

    return items


#pobieranie odkryć minor planets z MPC z danego miesiąca

def get_month_discoveries(year, month, progress, status):
    codes = MPC_CODES[month]
    discoveries = {}
    total_pages = 0

    for code in codes:
        offset = 0
        page_number = 0

        while True:
            items = get_mpc_page(
                int(year),
                code,
                offset
            )

            if not items:
                break

            page_number += 1
            total_pages += 1

            for item in items:
                designation = get_mpc_designation(item)

                if not designation:
                    continue

                if designation_matches(
                    designation,
                    year,
                    code
                ):
                    discoveries[designation] = item

            progress_value = min(
                0.05 + total_pages * 0.08,
                0.48
            )

            progress.progress(
                progress_value,
                text=f"MPC: code {code}, page {page_number}"
            )

            status.info(
                f"MPC - code {code} | "
                f"page {page_number} | "
                f"found objects: {len(discoveries):,}"
            )

            if len(items) < MPC_PAGE_SIZE:
                break

            offset += MPC_PAGE_SIZE

    return list(discoveries.values())


#download odkryć z wybranej MPC class 

@st.cache_data( ttl=CACHE_TTL, show_spinner=False)

def get_month_class_designations(year, month, list_name):
    """Returns MPC designations for objects discovered in a given month"""

    designations = set()

    for code in MPC_CODES[int(month)]:
        offset = 0

        while True:
            items = get_mpc_page(
                int(year),
                code,
                offset,
                list_name
            )

            if not items:
                break

            for item in items:
                designation = get_mpc_designation(item)
                if designation and designation_matches(designation, int(year), code):
                    designations.add(designation)

            if len(items) < MPC_PAGE_SIZE:
                break

            offset += MPC_PAGE_SIZE

    return sorted(designations)

#filtrowanie wyników po grupach obiektów i zakresach orbit

def filter_by_mpc_classes(df, year, month, selected_classes):
    if not selected_classes:
        return df.copy()

    selected_designations = set()

    # oficjalne listy MPC
    for class_label in selected_classes:
        if class_label not in MPC_CLASSES:
            continue

        list_name = MPC_CLASSES[class_label]

        selected_designations.update(
            get_month_class_designations(
                int(year),
                int(month),
                list_name
            )
        )

    # dodatkowe populacje (beta) - elementy orbit/JPL 
    a = pd.to_numeric(df["a"], errors="coerce")
    e = pd.to_numeric(df["e"], errors="coerce")
    inclination = pd.to_numeric(df["i"], errors="coerce")

    orbital_masks = {
        "Hildas (3:2 resonance candidates)": (a.between(3.7, 4.2, inclusive="both") & e.lt(0.3)),
        "Hungarias (orbital candidates)": (a.between(1.78, 2.00, inclusive="both") & e.lt(0.18) & inclination.between(16.0, 34.0, inclusive="both")),
        "Phocaeas (orbital candidates)": (a.between(2.25, 2.50, inclusive="both") & e.between(0.10, 0.35, inclusive="both") & inclination.between(18.0, 32.0, inclusive="both")),
        "Centaurs": (df["jpl_class"].fillna("").astype(str).str.upper().eq("CEN"))
    }

    for class_label in selected_classes:
        if class_label in orbital_masks:
            selected_designations.update(
                df.loc[orbital_masks[class_label], "designation"].tolist()
            )

    return df[
        df["designation"].isin(selected_designations)
    ].copy()


# ============================================================
# JPL SBDB QUERY API
# ============================================================

@st.cache_data(
    ttl=CACHE_TTL,
    show_spinner=False
)
def get_jpl_page(year, code, offset, numbered_ids=(), include_provisional=True):
    """Fetches the JPL SBDB results page for provisional and/or permament designations"""

    conditions = []

    # JPL pdes dla obiektów prowizorycznych: np. "2026 AA" lub historyczne "A924 AA".
    if include_provisional:
        year_prefix = re.escape(mpc_year_prefix(year))
        conditions.append(f"pdes|RE|^{year_prefix} {code}")

    # Dla ponumerowanych planetoid pole pdes zawiera numer permanentny.
    conditions.extend(
        f"pdes|EQ|{number}"
        for number in numbered_ids
    )

    if not conditions:
        return [], []

    constraints = {"OR": conditions}

    params = {
        "fields": "pdes,full_name,epoch,q,ad,H,a,e,i,om,w,class",
        "sb-kind": "a",
        "sb-cdata": json.dumps(
            constraints,
            separators=(",", ":")
        ),
        "limit": JPL_PAGE_SIZE,
        "limit-from": offset,
        "full-prec": "true"
    }

    data = request_json(
        JPL_QUERY_API,
        params
    )

    fields = data.get("fields", [])
    rows = data.get("data", [])

    if not isinstance(fields, list):
        raise RuntimeError(
            "JPL returned an invalid list of fields."
        )

    if not isinstance(rows, list):
        raise RuntimeError(
            "JPL returned an invalid data list."
        )

    return fields, rows


#pobieranie wyników z JPL SBDB Query API 

def get_jpl_objects(
    year,
    code,
    progress,
    status,
    progress_start,
    numbered_ids=()
):
    """Download provisional design (raz na half-design) oraz numbered w małych batches (nie dublować)"""

    objects_by_designation = {}

    numbered_ids = tuple(dict.fromkeys(
        str(number).strip()
        for number in numbered_ids
        if str(number).strip().isdigit()
    ))

    #dzielenie na partie po 50 numbered id
    batches = [
        numbered_ids[index:index + 50]
        for index in range(0, len(numbered_ids), 50)
    ]

    #oznaczenia provisional - 1 paczka, reszta w mniejszych po 50
    query_batches = [(batch, index == 0) for index, batch in enumerate(batches)]
    if not query_batches:
        query_batches = [((), True)]

    total_pages = 0
    total_batches = len(query_batches)

    for batch_index, (batch, include_provisional) in enumerate(query_batches):
        offset = 0
        page_number = 0

        while True:
            fields, rows = get_jpl_page(
                year,
                code,
                offset,
                batch,
                include_provisional
            )

            if not rows:
                break

            page_number += 1
            total_pages += 1

            for row in rows:
                if len(row) != len(fields):
                    continue

                item = dict(zip(fields, row))
                designation = normalize_designation(item.get("pdes"))

                if not designation:
                    continue

                objects_by_designation[designation] = {
                    "pdes": designation,
                    "full_name": item.get("full_name"),
                    "epoch": to_float(item.get("epoch")),
                    "q": to_float(item.get("q")),
                    "Q": to_float(item.get("ad")),
                    "H": to_float(item.get("H")),
                    "a": to_float(item.get("a")),
                    "e": to_float(item.get("e")),
                    "i": to_float(item.get("i")),
                    "om": to_float(item.get("om")),
                    "w": to_float(item.get("w")),
                    "jpl_class": item.get("class")
                }

            status.info(
                f"JPL - code {code} | batch {batch_index + 1}/{total_batches} | "
                f"page {page_number} | fetched records: {len(objects_by_designation):,}"
            )

            #0.52-0.96- przedział do pobierania postępu download z JPL
            batch_fraction = (batch_index + 1) / total_batches
            page_fraction = min(page_number * 0.08, 0.22)
            progress_value = min(
                progress_start + 0.20 * batch_fraction + page_fraction / total_batches,
                progress_start + 0.22
            )
            progress.progress(
                progress_value,
                text=f"JPL: fetching code {code}"
            )

            if len(rows) < JPL_PAGE_SIZE:
                break

            offset += JPL_PAGE_SIZE

    return list(objects_by_designation.values())


#pobieranie wyników z JPL dla miesiąca 

def get_month_jpl(year, month, progress, status, mpc_items):

    all_jpl = {}
    codes = MPC_CODES[month]

    #permid w MPC ma numer permanentny (ale zachowane pierwotne design)

    numbered_ids = tuple(dict.fromkeys(
        str(item.get("permid") or "").strip()
        for item in mpc_items
        if str(item.get("permid") or "").strip().isdigit()
    ))

    for index, code in enumerate(codes):
        progress_start = 0.52 if index == 0 else 0.76

        # Numery permanentne pobieramy tylko przy pierwszym kodzie.
        # Zapytanie EQ po numerze nie zależy od kodu półmiesiąca.
        ids_to_search = numbered_ids if index == 0 else ()

        objects = get_jpl_objects(year, code, progress,status,progress_start, ids_to_search)

        for item in objects:
            all_jpl[item["pdes"]] = item

    return list(all_jpl.values())


#łączenie results MPC i JPL

def merge_catalogues(mpc_items, jpl_items):

    rows = []

    jpl_by_designation = {}
    jpl_by_number = {}

    for item in jpl_items:

        designation = normalize_designation(
            item.get("pdes")
        )

        if designation:
            jpl_by_designation[designation] = item

        if designation.isdigit():
            jpl_by_number[designation] = item

    for item in mpc_items:

        designation = get_mpc_designation(item)

        permid = str(item.get("permid") or "").strip()

        mpc_orbit = extract_mpc_orbit(item)

        jpl_item = jpl_by_designation.get(designation)

        if jpl_item is None and permid:
            jpl_item = jpl_by_number.get(permid)

        row = {
            "designation": designation,
            "name": item.get("name"),
            "permid": permid or None,
            "epoch": (
                to_float(jpl_item.get("epoch"))
                if jpl_item is not None else None
            ),
            #pełny zestaw orbital elements do asteroid profiles - większość z mpc
            "_profile_q": to_float(jpl_item.get("q")) if jpl_item is not None else None,
            "_profile_Q": to_float(jpl_item.get("Q")) if jpl_item is not None else None,
            "_profile_H": to_float(jpl_item.get("H")) if jpl_item is not None else None,
            "_profile_a": to_float(jpl_item.get("a")) if jpl_item is not None else None,
            "_profile_e": to_float(jpl_item.get("e")) if jpl_item is not None else None,
            "_profile_i": to_float(jpl_item.get("i")) if jpl_item is not None else None,
            "_profile_Omega": to_float(jpl_item.get("om")) if jpl_item is not None else None,
            "_profile_omega": to_float(jpl_item.get("w")) if jpl_item is not None else None,
            "jpl_class": (
                jpl_item.get("jpl_class")
                if jpl_item is not None
                else None
            ),
            #oientacja orbity z JPL SBDB
            "Omega": (to_float(jpl_item.get("om"))if jpl_item is not None else None),
            "omega": ( to_float(jpl_item.get("w")) if jpl_item is not None else None)
        }

        mpc_count = 0
        jpl_count = 0

        for field in ORBIT_FIELDS:
            mpc_value = mpc_orbit.get(field)
            jpl_value = (jpl_item.get(field)if jpl_item is not None else None)

            if mpc_value is not None:
                row[field] = mpc_value
                mpc_count += 1

            elif jpl_value is not None:
                row[field] = jpl_value
                jpl_count += 1

            else:
                row[field] = None

        row["jpl_match"] = jpl_item is not None

        if mpc_count and jpl_count:
            row["source"] = "MPC + JPL"
        elif mpc_count:
            row["source"] = "MPC"
        elif jpl_count:
            row["source"] = "JPL"
        else:
            row["source"] = "No orbital data"

        rows.append(row)

    df = pd.DataFrame(rows)

    if df.empty:
        return df

    for field in ORBIT_FIELDS + ORBIT_3D_FIELDS:

        df[field] = pd.to_numeric(
            df[field],
            errors="coerce"
        )

    df = df.drop_duplicates(
        subset=["designation"],
        keep="first"
    )

    #chronoligiczne sortowanie design

    df["_mpc_sort_key"] = df["designation"].apply(mpc_chronological_sort_key)

    df = df.sort_values(
        "_mpc_sort_key"
    ).drop(
        columns=["_mpc_sort_key"]
    ).reset_index(drop=True)

    return df


#ładowanie danych i rakieta

def load_data(year, month):
    progress_col, rocket_col = st.columns([20, 1])
    progress = progress_col.progress(
        0,
        text="Starting download..."
    )

    rocket_placeholder = rocket_col.empty()

    #wyswietlenie rakiety
    rocket_placeholder.markdown(
        """
        <div class="rocket-animation">
            <span class="rocket">🚀</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    status = st.empty()

    mpc_items = get_month_discoveries(
        year,
        month,
        progress,
        status
    )

    if not mpc_items:

        progress.empty()
        status.empty()
        rocket_placeholder.empty()

        return pd.DataFrame(), {
            "mpc_count": 0,
            "jpl_count": 0,
            "matched_count": 0
        }

    jpl_items = get_month_jpl(
        year,
        month,
        progress,
        status,
        mpc_items
    )

    progress.progress(
        0.96,
        text="Merging MPC and JPL catalogues..."
    )

    df = merge_catalogues(
        mpc_items,
        jpl_items
    )

    progress.progress(
        1.0,
        text="Data retrieval complete."
    )

    status.success(
        f"Analysis complete: {len(df):,} objects processed."
    )

    #ukrycie rakiety po pobraniu danych
    rocket_placeholder.empty()

    stats = {
        "mpc_count": len(mpc_items),
        "jpl_count": len(jpl_items),
        "matched_count": int(df["jpl_match"].sum())
    }

    return df, stats


#ranking

def show_ranking(df, title, field, minimum=True, unit=""):

    available = df.dropna(
        subset=[field]
    )

    st.subheader(title)

    if available.empty:

        st.info("No data available.")
        return

    if minimum:
        obj = available.loc[
            available[field].idxmin()]

    else:
        obj = available.loc[
            available[field].idxmax()]

    display_designation = get_display_designation(obj)

    st.markdown(
        f"""
        <div style="
            background-color:#142440;
            border:1px solid #26385d;
            border-radius:12px;
            padding:16px;
        ">
            <div style="color:#9db2d6;font-size:13px;">
                {display_designation}
            </div>
            <div style="color:#7dd3fc;font-size:27px;font-weight:bold;">
                {obj[field]:.6g} {unit}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


#wykres histogramu (orbital parameter distribution)

def show_histogram(df, field):

    values = pd.to_numeric(
        df[field],
        errors="coerce"
    ).dropna()

    if values.empty:

        st.info("No data available to create the plot.")
        return

    bin_width = HISTOGRAM_BIN_WIDTHS[field]

    min_value = values.min()
    max_value = values.max()

    if field == "H" and min_value >= 0:
        bin_start = 0.0

    else:
        bin_start = (
            int(min_value // bin_width) * bin_width
        )

    bin_end = (
        int(max_value // bin_width) + 1
    ) * bin_width

    if bin_end <= bin_start:

        bin_end = bin_start + bin_width

    bins = [
        bin_start + i * bin_width
        for i in range(
            int(round((bin_end - bin_start) / bin_width)) + 1
        )
    ]

    categories = pd.cut(
        values,
        bins=bins,
        right=False,
        include_lowest=True
    )

    histogram = categories.value_counts(
        sort=False
    )

    labels = [
        f"{interval.left:g}–{interval.right:g}"
        for interval in histogram.index
    ]

    chart_data = pd.DataFrame({
        "Interval": labels,
        "Number of objects": histogram.values
    })

    fig = px.bar(
        chart_data,
        x="Interval",
        y="Number of objects",
        category_orders={
            "Interval": labels
        },
        color_discrete_sequence=["#38bdf8"],
        hover_data={
            "Interval": True,
            "Number of objects": True
        }
    )

    fig.update_traces(
        marker_line_color="#7dd3fc",
        marker_line_width=0.5,
        hovertemplate=(
            "<b>Interval:</b> %{x}<br>"
            "<b>Number of objects:</b> %{y:,}"
            "<extra></extra>"
        )
    )

    fig.update_layout(
        height=500,
        template="plotly_dark",
        paper_bgcolor="#080d1b",
        plot_bgcolor="#101a30",
        font=dict(
            color="#e8eefc",
            family="Arial"
        ),
        margin=dict(
            l=55,
            r=30,
            t=30,
            b=100
        ),
        xaxis_title=FIELD_LABELS[field],
        yaxis_title="Number of asteroids",
        bargap=0.08,
        dragmode="pan",
        hoverlabel=dict(
            bgcolor="#142440",
            font_color="#ffffff"
        )
    )

    fig.update_xaxes(
        categoryorder="array",
        categoryarray=labels,
        tickangle=-45,
        showgrid=False,
        automargin=True
    )

    fig.update_yaxes(
        rangemode="tozero",
        gridcolor="#26385d",
        zerolinecolor="#526987"
    )

    #nie wyjechanie wykresem w pustą przestrzen (zawsze wykres od default krawędzi)

    x_min = -0.5
    x_max = len(labels) - 0.5

    y_min = 0
    y_max = max(histogram.values) * 1.15

    fig.update_xaxes(
        range=[x_min, x_max],
        minallowed=x_min,
        maxallowed=x_max
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config=PLOTLY_CONFIG,
        key=f"histogram_{field}"
    )

    st.caption(
        f"Bin width: {bin_width:g} | "
        f"Objects analysed: {len(values):,}"
    )


#q-Q distribution - wykres

def add_plot_class_column(data):
    """dodanie klas JPl do każdego obiektu na plot"""
    result = data.copy()
    if "jpl_class" in result.columns:
        result["plot_class"] = result["jpl_class"].apply(classify_orbit_for_plot)
    else:
        result["plot_class"] = "Unclassified"
    result["plot_class"] = result["plot_class"].fillna("Unclassified")
    return result


def get_plot_class_colors(class_order):
    """definicja stałych kolorów dla klas JPL na plotcie"""
    return {
        label: JPL_CLASS_COLORS.get(
            label, ORBIT_CLASS_COLORS[index % len(ORBIT_CLASS_COLORS)]
        )
        for index, label in enumerate(class_order)
    }


def show_scatter_plot(df):
    required = ["q", "Q", "designation"]
    if "permid" in df.columns:
        required.append("permid")
    if "jpl_class" in df.columns:
        required.append("jpl_class")

    scatter_data = df[required].copy()
    scatter_data["display_designation"] = scatter_data.apply(
        get_display_designation, axis=1
    )
    scatter_data["q"] = pd.to_numeric(scatter_data["q"], errors="coerce")
    scatter_data["Q"] = pd.to_numeric(scatter_data["Q"], errors="coerce")
    scatter_data = scatter_data.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["q", "Q"]
    )
    scatter_data = add_plot_class_column(scatter_data)

    if scatter_data.empty:
        st.info("Not enough q and Q data available.")
        return

    class_order = sorted(scatter_data["plot_class"].unique())
    fig = px.scatter(
        scatter_data,
        x="q",
        y="Q",
        hover_name="display_designation",
        color="plot_class",
        custom_data=["plot_class"],
        color_discrete_map=get_plot_class_colors(class_order),
        category_orders={"plot_class": class_order},
        opacity=0.78
    )
    fig.update_traces(
        marker=dict(size=7, line=dict(width=0.4, color="#7dd3fc")),
        hovertemplate=(
            "<b>%{hovertext}</b><br>"
            "Orbit type: %{customdata[0]}<br>"
            "Perihelion distance q: %{x:.6g} AU<br>"
            "Aphelion distance Q: %{y:.6g} AU"
            "<extra></extra>"
        )
    )
    fig.update_layout(
        height=600,
        template="plotly_dark",
        paper_bgcolor="#080d1b",
        plot_bgcolor="#101a30",
        font=dict(color="#e8eefc", family="Arial"),
        xaxis_title="Perihelion distance q [AU]",
        yaxis_title="Aphelion distance Q [AU]",
        legend_title_text="Orbit type (JPL)",
        dragmode="pan",
        hoverlabel=dict(bgcolor="#142440", font_color="#ffffff")
    )
    fig.update_xaxes(gridcolor="#26385d", rangemode="tozero")
    fig.update_yaxes(gridcolor="#26385d", rangemode="tozero")

    x_min = max(0, scatter_data["q"].min() - (scatter_data["q"].max() - scatter_data["q"].min()) * 0.05)
    x_max = scatter_data["q"].max() + (scatter_data["q"].max() - scatter_data["q"].min()) * 0.05
    y_min = max(0, scatter_data["Q"].min() - (scatter_data["Q"].max() - scatter_data["Q"].min()) * 0.05)
    y_max = scatter_data["Q"].max() + (scatter_data["Q"].max() - scatter_data["Q"].min()) * 0.05

    if x_max <= x_min:
        x_max = x_min + 0.1
    if y_max <= y_min:
        y_max = y_min + 0.1

    fig.update_xaxes(range=[x_min, x_max])
    fig.update_yaxes(range=[y_min, y_max])
    fig = apply_zoom_limits(fig, x_min, x_max, y_min, y_max)

    st.plotly_chart(
        fig, use_container_width=True, config=PLOTLY_CONFIG, key="scatter_q_Q"
    )


def show_orbital_relationship_plot(df, x_field, y_field, x_title, y_title, chart_key):
    required = [x_field, y_field, "designation"]
    if "permid" in df.columns:
        required.append("permid")
    if "jpl_class" in df.columns:
        required.append("jpl_class")

    scatter_data = df[required].copy()
    scatter_data["display_designation"] = scatter_data.apply(
        get_display_designation, axis=1
    )
    for field in (x_field, y_field):
        scatter_data[field] = pd.to_numeric(scatter_data[field], errors="coerce")

    scatter_data = scatter_data.replace([np.inf, -np.inf], np.nan).dropna(
        subset=[x_field, y_field]
    )
    scatter_data = add_plot_class_column(scatter_data)

    if scatter_data.empty:
        st.info("Not enough data to create this plot.")
        return

    class_order = sorted(scatter_data["plot_class"].unique())
    fig = px.scatter(
        scatter_data,
        x=x_field,
        y=y_field,
        hover_name="display_designation",
        color="plot_class",
        custom_data=["plot_class"],
        color_discrete_map=get_plot_class_colors(class_order),
        category_orders={"plot_class": class_order},
        opacity=0.78
    )
    fig.update_traces(
        marker=dict(size=7, line=dict(width=0.4, color="#7dd3fc")),
        hovertemplate=(
            "<b>%{hovertext}</b><br>"
            "Orbit type: %{customdata[0]}<br>"
            f"{x_title}: %{{x:.6g}}<br>"
            f"{y_title}: %{{y:.6g}}"
            "<extra></extra>"
        )
    )
    fig.update_layout(
        height=600,
        template="plotly_dark",
        paper_bgcolor="#080d1b",
        plot_bgcolor="#101a30",
        font=dict(color="#e8eefc", family="Arial"),
        xaxis_title=x_title,
        yaxis_title=y_title,
        legend_title_text="Orbit type (JPL)",
        dragmode="pan",
        hoverlabel=dict(bgcolor="#142440", font_color="#ffffff")
    )
    fig.update_xaxes(gridcolor="#26385d")
    fig.update_yaxes(gridcolor="#26385d")

    x_min_value, x_max_value = scatter_data[x_field].min(), scatter_data[x_field].max()
    y_min_value, y_max_value = scatter_data[y_field].min(), scatter_data[y_field].max()
    x_margin = (x_max_value - x_min_value) * 0.05
    y_margin = (y_max_value - y_min_value) * 0.05
    if x_margin == 0:
        x_margin = max(abs(x_min_value) * 0.05, 0.05)
    if y_margin == 0:
        y_margin = max(abs(y_min_value) * 0.05, 0.05)

    x_min, x_max = x_min_value - x_margin, x_max_value + x_margin
    y_min, y_max = y_min_value - y_margin, y_max_value + y_margin

    fig.update_xaxes(range=[x_min, x_max])
    fig.update_yaxes(range=[y_min, y_max])
    fig = apply_zoom_limits(fig, x_min, x_max, y_min, y_max)

    st.plotly_chart(
        fig, use_container_width=True, config=PLOTLY_CONFIG, key=chart_key
    )



#wizualizacja orbit 3D

def deg2rad(value):
    return np.deg2rad(value)


def orbit_xyz(a, e, i_deg, Omega_deg, omega_deg, n=120):
    """heliocentryczne wspoórzędne punktów orbity keplerowskiej - obsługa orbit eliptycznych - (0 <= e < 1, a > 0"""

    a = float(a)
    e = float(e)

    if not np.isfinite(a) or not np.isfinite(e) or a <= 0 or not 0 <= e < 1:
        raise ValueError("Visualising a closed orbit requires a > 0 and 0 ≤ e < 1.")

    i = deg2rad(float(i_deg))
    Omega = deg2rad(float(Omega_deg))
    omega = deg2rad(float(omega_deg))

    nu = np.linspace(0, 2 * np.pi, int(n))
    denominator = 1 + e * np.cos(nu)

    if np.any(np.isclose(denominator, 0)):
        raise ValueError("Invalid denominator in the orbit equation.")

    r = a * (1 - e**2) / denominator

    xp = r * np.cos(nu)
    yp = r * np.sin(nu)

    # Obrót o argument peryhelium, inklinację i długość węzła.
    x1 = xp * np.cos(omega) - yp * np.sin(omega)
    y1 = xp * np.sin(omega) + yp * np.cos(omega)

    x2 = x1
    y2 = y1 * np.cos(i)
    z2 = y1 * np.sin(i)

    x = x2 * np.cos(Omega) - y2 * np.sin(Omega)
    y = x2 * np.sin(Omega) + y2 * np.cos(Omega)

    return pd.DataFrame({"x": x, "y": y, "z": z2})


PLANET_ELEMENTS = [
    {"planet": "Mercury", "a": 0.387, "e": 0.2056, "i": 7.00, "Omega": 48.33, "omega": 29.12},
    {"planet": "Venus", "a": 0.723, "e": 0.0068, "i": 3.39, "Omega": 76.68, "omega": 54.88},
    {"planet": "Earth", "a": 1.000, "e": 0.0167, "i": 0.00, "Omega": 0.00, "omega": 102.94},
    {"planet": "Mars", "a": 1.524, "e": 0.0934, "i": 1.85, "Omega": 49.56, "omega": 286.50},
    {"planet": "Jupiter", "a": 5.203, "e": 0.0489, "i": 1.30, "Omega": 100.46, "omega": 273.87},
    {"planet": "Saturn", "a": 9.537, "e": 0.0565, "i": 2.49, "Omega": 113.71, "omega": 339.39},
    {"planet": "Uranus", "a": 19.191, "e": 0.0472, "i": 0.77, "Omega": 74.01, "omega": 96.94},
    {"planet": "Neptune", "a": 30.07, "e": 0.0086, "i": 1.77, "Omega": 131.79, "omega": 273.18}
]

PLANET_COLORS = {
    "Mercury": "#ffb6c1",
    "Venus": "#dda0dd",
    "Earth": "#1e90ff",
    "Mars": "#ff4500",
    "Jupiter": "#ffa500",
    "Saturn": "#f0e68c",
    "Uranus": "#00ced1",
    "Neptune": "#4682b4"
}

ORBIT_CLASS_COLORS = [
    "#38bdf8", "#f97316", "#a78bfa", "#34d399",
    "#f472b6", "#facc15", "#60a5fa", "#fb7185",
    "#2dd4bf", "#c084fc", "#fda4af", "#a3e635"
]

JPL_CLASS_NAMES = {
    "IEO": "Atiras",
    "ATE": "Atens",
    "APO": "Apollos",
    "AMO": "Amors",
    "MCA": "Mars-Crossers",
    "IMB": "Inner Main-Belt Asteroids",
    "MBA": "Main-Belt Asteroids",
    "OMB": "Outer Main-Belt Asteroids",
    "TJN": "Jupiter Trojans",
    "CEN": "Centaurs",
    "TNO": "Trans-Neptunian Objects",
    "AST": "Other",
}


# Stała paleta klas JPL - ten sam kolor oznacza tę samą populację na każdym plotcie
JPL_CLASS_COLORS = {
    "Atiras": "#f97316",
    "Atens": "#fb7185",
    "Apollos": "#facc15",
    "Amors": "#a78bfa",
    "Mars-Crossers": "#34d399",
    "Inner Main-Belt Asteroids": "#a3e635",
    "Main-Belt Asteroids": "#60a5fa",
    "Outer Main-Belt Asteroids": "#2dd4bf",
    "Jupiter Trojans": "#f472b6",
    "Centaurs": "#c084fc",
    "Trans-Neptunian Objects": "#38bdf8",
    "Other": "#fda4af",
    "Unclassified": "#94a3b8",
}


def classify_orbit_for_plot(value):
    """zamiana klas technicznych na czytelne nazwy"""
    if value is None or pd.isna(value) or not str(value).strip():
        return "Unclassified"

    code = str(value).strip().upper()
    return JPL_CLASS_NAMES.get(code, code)


def create_orbit_visualization(
    orbit_df,
    points_per_orbit=120,
    color_by_class=True
):
    #tworzenie wizualizacji 3D z planetami i Słońcem - orbity asteroid są grupowane według klasy JPL.
    fig = go.Figure()

    #słońce
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[0],
        mode="markers+text",
        marker=dict(size=8, color="#facc15"),
        text=["Sun"],
        textposition="bottom center",
        textfont=dict(color="#facc15", size=13),
        name="Sun",
        hoverinfo="skip"
    ))

    #układ odniesienia (stały) - planety
    for planet in PLANET_ELEMENTS:
        p_orbit = orbit_xyz(
            planet["a"], planet["e"], planet["i"],
            planet["Omega"], planet["omega"], n=points_per_orbit
        )
        fig.add_trace(go.Scatter3d(
            x=p_orbit["x"], y=p_orbit["y"], z=p_orbit["z"],
            mode="lines",
            line=dict(color=PLANET_COLORS[planet["planet"]], width=3),
            name=planet["planet"],
            legendgroup=f"planet_{planet['planet']}",
            hoverinfo="skip"
        ))

    plot_data = orbit_df.copy()
    plot_data["plot_class"] = plot_data["jpl_class"].apply(classify_orbit_for_plot)

    if not color_by_class:
        plot_data["plot_class"] = "Minor Planets"

    categories = list(dict.fromkeys(plot_data["plot_class"].tolist()))
    color_map = {
        category: ORBIT_CLASS_COLORS[index % len(ORBIT_CLASS_COLORS)]
        for index, category in enumerate(categories)
    }

    plotted_count = 0

    #1 Scatter3D na grupę - dzięki temu nie np. 1000 obiektów wykresu (tylko jeden na MBA, TNO etc)
    for category in categories:
        subset = plot_data[plot_data["plot_class"] == category]

        xs, ys, zs, customdata = [], [], [], []

        for row in subset.itertuples(index=False):
            try:
                curve = orbit_xyz(
                    row.a, row.e, row.i, row.Omega, row.omega,
                    n=points_per_orbit
                )
            except (TypeError, ValueError, FloatingPointError):
                continue

            object_row = pd.Series(row._asdict())
            designation = get_display_designation(object_row)
            display_name = get_display_object_label(object_row)

            xs.extend(curve["x"].tolist() + [None])
            ys.extend(curve["y"].tolist() + [None])
            zs.extend(curve["z"].tolist() + [None])

            singular_class_labels = {
                "Atiras": "Atira", "Atens": "Aten", "Apollos": "Apollo",
                "Amors": "Amor", "Mars-Crossers": "Mars-crosser",
                "Inner Main-Belt Asteroids": "Inner Main-Belt Asteroid",
                "Main-Belt Asteroids": "Main-Belt Asteroid",
                "Outer Main-Belt Asteroids": "Outer Main-Belt Asteroid",
                "Jupiter Trojans": "Jupiter Trojan", "Centaurs": "Centaur",
                "Trans-Neptunian Objects": "Trans-Neptunian Object",
                "Other": "Other", "Unclassified": "Unclassified",
                "Minor Planets": "Minor Planet",
            }
            # In asteroid profiles, all asteroid traces share one visual
            # category ("Minor Planets") so the trace can keep a single colour.
            # The hover label must still use the individual object's JPL class.
            orbit_type_category = (
                classify_orbit_for_plot(getattr(row, "jpl_class", None))
                if not color_by_class
                else category
            )
            orbit_type_label = singular_class_labels.get(
                orbit_type_category,
                orbit_type_category
            )

            hover_row = [
                display_name, designation, orbit_type_label,
                float(row.a), float(row.e), float(row.i),
                float(row.Omega), float(row.omega)
            ]
            customdata.extend([hover_row] * len(curve))
            customdata.append([None] * 8)

            plotted_count += 1

        if xs:
            fig.add_trace(go.Scatter3d(
                x=xs, y=ys, z=zs,
                mode="lines",
                line=dict(color=color_map[category], width=2),
                name=f"{category} ({sum(1 for _ in subset.itertuples())})",
                legendgroup=f"class_{category}",
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Designation: %{customdata[1]}<br>"
                    "Orbit type: %{customdata[2]}<br>"
                    "a = %{customdata[3]:.5f} AU<br>"
                    "e = %{customdata[4]:.5f}<br>"
                    "i = %{customdata[5]:.4f}°<br>"
                    "Ω = %{customdata[6]:.4f}°<br>"
                    "ω = %{customdata[7]:.4f}°"
                    "<extra></extra>"
                )
            ))

    fig.update_layout(
        height=780,
        template="plotly_dark",
        paper_bgcolor="#080d1b",
        plot_bgcolor="#080d1b",
        font=dict(color="#e8eefc", family="Arial"),
        margin=dict(l=0, r=0, t=25, b=0),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.08,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(16,26,48,0.82)",
            font=dict(size=11, color="#e8eefc"),
            itemclick=False,
            itemdoubleclick=False
        ),
        scene=dict(
            bgcolor="#080d1b",
            #siatka przestrzenna
            xaxis=dict(
                title=dict(text=""),
                backgroundcolor="#0b1426",
                gridcolor="rgba(105,130,170,0.30)",
                zerolinecolor="rgba(150,175,215,0.48)",
                showbackground=True,
                showgrid=True,
                showline=False,
                showticklabels=False,
                ticks="",
                showspikes=False,
                zeroline=True
            ),
            yaxis=dict(
                title=dict(text=""),
                backgroundcolor="#0b1426",
                gridcolor="rgba(105,130,170,0.30)",
                zerolinecolor="rgba(150,175,215,0.48)",
                showbackground=True,
                showgrid=True,
                showline=False,
                showticklabels=False,
                ticks="",
                showspikes=False,
                zeroline=True
            ),
            zaxis=dict(
                title=dict(text=""),
                backgroundcolor="#0b1426",
                gridcolor="rgba(105,130,170,0.30)",
                zerolinecolor="rgba(150,175,215,0.48)",
                showbackground=True,
                showgrid=True,
                showline=False,
                showticklabels=False,
                ticks="",
                showspikes=False,
                zeroline=True
            ),
            aspectmode="data",
            camera=dict(eye=dict(x=1.45, y=1.45, z=1.15))
        ),
        hoverlabel=dict(bgcolor="#142440", font_color="#ffffff")
    )

    return fig, plotted_count

#asteroid profile

def show_asteroid_profile(data, key_prefix, default_designation=None):
    required = ["designation", "a", "e", "i", "Omega", "omega"]
    missing_columns = [column for column in required if column not in data.columns]
    if missing_columns:
        st.info("The selected dataset does not contain all orbital elements needed for an orbit profile.")
        return

    profile_data = data.copy()
    profile_fields = {
        "q": "_profile_q",
        "Q": "_profile_Q",
        "H": "_profile_H",
        "a": "_profile_a",
        "e": "_profile_e",
        "i": "_profile_i",
        "Omega": "_profile_Omega",
        "omega": "_profile_omega"
    }
    for field, source_field in profile_fields.items():
        if source_field in profile_data.columns:
            profile_data[field] = pd.to_numeric(
                profile_data[source_field], errors="coerce"
            )
        else:
            profile_data[field] = pd.to_numeric(
                profile_data[field], errors="coerce"
            )

    profile_data = profile_data.dropna(
        subset=["a", "e", "i", "Omega", "omega"]
    )
    profile_data = profile_data[
        profile_data["a"].gt(0)
        & profile_data["e"].ge(0)
        & profile_data["e"].lt(1)
    ].copy()

    if profile_data.empty:
        st.info("No objects in this selection have complete elements for a closed-orbit profile.")
        return

    profile_data["designation"] = profile_data["designation"].astype(str)
    profile_data = profile_data.drop_duplicates("designation", keep="first")

    def make_label(row):
        return get_display_object_label(row)

    labels = {
        make_label(row): row["designation"]
        for _, row in profile_data.iterrows()
    }
    options = list(labels.keys())
    default_label = next(
        (label for label, designation in labels.items()
         if designation == str(default_designation)),
        options[0]
    )
    if default_designation is not None and not any(
        designation == str(default_designation)
        for designation in labels.values()
    ):
        st.info(
            "The ranked object does not have a complete JPL orbital solution "
            "for a 3D profile. You can select another object with complete elements."
        )

    selected_label = st.selectbox(
        "Select an asteroid",
        options=options,
        index=options.index(default_label),
        key=f"{key_prefix}_selector"
    )
    selected_designation = labels[selected_label]
    asteroid = profile_data.loc[
        profile_data["designation"].eq(selected_designation)
    ].iloc[0]

    orbit_type_labels = {
        "IEO": "Atira",
        "ATE": "Aten",
        "APO": "Apollo",
        "AMO": "Amor",
        "MCA": "Mars-crosser",
        "IMB": "Inner Main-Belt Asteroid",
        "MBA": "Main-Belt Asteroid",
        "OMB": "Outer Main-Belt Asteroid",
        "TJN": "Jupiter Trojan",
        "CEN": "Centaur",
        "TNO": "Trans-Neptunian Object",
        "AST": "Other"
    }

    orbit_type = orbit_type_labels.get(
        str(asteroid.get("jpl_class", "")).strip().upper(),
        "Unclassified"
    )

    st.markdown(f"**Orbit type:** {orbit_type}")

    st.markdown(f"**{selected_label}**")
    st.caption(
        "The asteroid curve uses one complete JPL orbital solution. "
        "Planetary curves are fixed illustrative reference orbits, not "
        "ephemerides propagated to the asteroid's epoch."
    )

    element_columns = st.columns(4)
    element_values = [
        ("a", f"{asteroid['a']:.6g} AU"),
        ("e", f"{asteroid['e']:.6g}"),
        ("q", f"{asteroid['q']:.6g} AU" if pd.notna(asteroid.get("q")) else "—"),
        ("Q", f"{asteroid['Q']:.6g} AU" if pd.notna(asteroid.get("Q")) else "—"),
        ("i", f"{asteroid['i']:.5f}°"),
        ("Ω", f"{asteroid['Omega']:.5f}°"),
        ("ω", f"{asteroid['omega']:.5f}°"),
        ("H", f"{asteroid['H']:.3g} mag" if pd.notna(asteroid.get("H")) else "—")
    ]
    for index, (label, value) in enumerate(element_values):
        element_columns[index % 4].metric(label, value)

    epoch = to_float(asteroid.get("epoch"))
    if epoch is not None:
        st.caption(
            f"Orbital elements epoch: JD {epoch:.6f} TDB "
            "(JPL standard MPC epoch; object-specific)"
        )
    else:
        st.caption(
            "Orbital elements epoch: not returned by the source for this object."
        )

    profile_fig, plotted = create_orbit_visualization(
        
        profile_data.loc[
            profile_data["designation"].eq(selected_designation)
        ],
        points_per_orbit=180,
        color_by_class=False
    )

        #dla wszystkich plotów
    display_designation = get_display_designation(asteroid)

    # Replace the generic legend entry with the actual designation.
    asteroid_trace = next(
        (trace for trace in profile_fig.data
         if trace.legendgroup == "class_Minor Planets"),
        None
    )

    if asteroid_trace is not None:
        asteroid_trace.name = display_designation
        asteroid_trace.line.color = "#5dc219"

    profile_fig.update_layout(height=620)

    render_3d_orbit_with_export(
        profile_fig,
        filename=(
            "AstroInfo_orbit_"
            + re.sub(
                r"[^A-Za-z0-9_-]+",
                "_",
                str(selected_designation)
            )
        ),
        height=680,
        export_width=1800,
        export_height=1400,
        export_scale=2
    )



#sidebar

st.sidebar.title("🪐 AstroInfo")

st.sidebar.caption(
    "Asteroid Discovery Dashboard"
)

month_name = st.sidebar.selectbox(
    "Select month",
    MONTHS
)

month = MONTHS.index(month_name) + 1

current_year = date.today().year

year = st.sidebar.number_input(
    "Select year",
    min_value=1800,
    max_value=current_year,
    value=current_year,
    step=1
)

selected_classes = st.sidebar.multiselect(
    "Filter populations and orbital classes",
    options=list(MPC_CLASSES.keys()) + list(ORBITAL_GROUPS.keys()),
    default=[],
    help=(
        "All objects are included by default. "
        "You can select one or more classes; the results will be combined. "
        "Hildas, Hungarias, and Phocaeas are filtered using ranges of "
        "orbital elements, while Centaurs are filtered using the JPL CEN class."
    )
)

st.sidebar.caption(
    "No selection = all classes"
)

st.sidebar.divider()

st.sidebar.markdown("### Data sources")

st.sidebar.caption(
    "Minor Planet Center - List API"
)

st.sidebar.caption(
    "NASA/JPL - SBDB Query API"
)

st.sidebar.caption(
    "MPC/JPL data and class cache: 24 hours"
)

if st.sidebar.button(
    "🔄 Clear cache and refresh",
    use_container_width=True
):

    get_mpc_page.clear()
    get_month_class_designations.clear()
    get_jpl_page.clear()
    get_mpc_discovery_observation.clear()
    get_mpc_observatory_codes.clear()

    st.rerun()

#nagłówek

st.title("🪐 AstroInfo")
st.markdown("### Asteroid Discovery Dashboard")
st.write(f"Analysis of asteroids discovered in: "f"**{month_name} {int(year)}**")

if selected_classes:
    st.caption( "Active MPC classes: " + ", ".join(selected_classes))
else:
    st.caption("Active MPC classes: all")

codes = MPC_CODES[month]

st.info(
    f"Year: **{int(year)}** | "
    f"Half-month codes: **{codes[0]}** and **{codes[1]}**."
)

#pobieranie danych

try:

    df, stats = load_data( int(year), int(month) )
    all_df = df.copy() #kopia katalogu z design dla danego month (zapasowo)

    if selected_classes and not df.empty:
        with st.spinner("Retrieving the selected class lists from the MPC..."):
            df = filter_by_mpc_classes(df, int(year),  int(month),  selected_classes)

except Exception as error:

    st.error("An error occurred while retrieving the data.")
    st.exception(error)
    st.stop()


if df.empty:

    if selected_classes and not all_df.empty:
        st.warning("No objects belonging to the selected class or classes were found for this month." )
        st.caption(f"The full monthly catalogue contains {len(all_df):,} objects. Change the class selection to view other objects.")
    else:
        st.warning("No asteroids were found for the selected month." )

    st.stop()

if selected_classes:
    st.info(f"After applying the class filter, **{len(df):,}** of the **{len(all_df):,}** objects for the selected month remain.")


#nawigacja strony

dashboard_tab, orbit_tab, about_tab = st.tabs([
    "📊 Dashboard",
    "🌌 Orbit Viewer",
    "👩‍🚀 About Me"
])


with dashboard_tab:

    #podsumowanie

    st.divider()
    st.header("📈 Overview")

    mpc_orbit_count = int(df["source"].isin(["MPC", "MPC + JPL"]).sum())
    jpl_match_count = int(df["jpl_match"].sum())
    no_orbit_count = int(df[ORBIT_FIELDS].notna().sum(axis=1).eq(0).sum())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Number of objects", f"{len(df):,}")
    col2.metric("Objects with MPC orbital data", f"{mpc_orbit_count:,}")
    col3.metric("JPL matches", f"{jpl_match_count:,}")
    col4.metric("No orbital data", f"{no_orbit_count:,}")

    #dostępność parameters

    st.subheader(
        "Orbital parameter availability"
    )

    columns = st.columns(6)

    for column, field in zip(columns, ORBIT_FIELDS):

        column.metric(
            field,
            f"{df[field].notna().sum():,}"
        )

    complete_count = int(
        df[ORBIT_FIELDS].notna().all(axis=1).sum()
    )

    st.metric(
        "Objects with all six orbital parameters",
        f"{complete_count:,}"
    )


    #statystyki odkryć - rank observatories

    st.divider()
    st.header("🔭 Observatory Discovery Statistics")
    st.markdown(
        "Ranking of observatories credited in MPC-flagged discovery observations "
        "for objects discovered in the selected month."
    )
    st.caption(
        "Each asteroid is counted once using its original provisional designation. "
        "By default, the ranking covers all objects discovered in the month; "
        "when class filters are active, it covers only the selected populations."
    )

   #domyślnie - cały miesiąc, przy wyborze grupy - ta grupa
    observatory_source_df = df.copy() if selected_classes else all_df.copy()
    observatory_filter_id = "|".join(sorted(selected_classes)) if selected_classes else "all"
    observatory_result_key = (
        f"observatory_discovery_{int(year)}_{int(month):02d}_{observatory_filter_id}"
    )
    observatory_expected_count = (
        observatory_source_df["designation"].nunique()
        if "designation" in observatory_source_df.columns else 0
    )

    st.caption(
        f"Number of objects used for this ranking: {len(observatory_source_df):,} objects "
        f"({'selected classes' if selected_classes else 'all classes'})."
    )

    if st.button(
        "Generate observatory ranking",
        key=f"generate_observatory_ranking_{int(year)}_{int(month):02d}_{observatory_filter_id}",
        use_container_width=False
    ):
        observatory_progress_col, observatory_rocket_col = st.columns([20, 1])
        observatory_progress = observatory_progress_col.progress(
            0, text="Preparing MPC discovery queries..."
        )
        observatory_rocket = observatory_rocket_col.empty()
        observatory_rocket.markdown(
            """
            <div class="rocket-animation">
                <span class="rocket">🚀</span>
            </div>
            """,
            unsafe_allow_html=True
        )
        observatory_status = st.empty()
        try:
            ranking, failed_observatory_queries, checked_objects = get_month_observatory_discoveries(
                observatory_source_df,
                progress=observatory_progress,
                status=observatory_status
            )
            st.session_state[observatory_result_key] = {
                "ranking": ranking,
                "failed": failed_observatory_queries,
                "checked": checked_objects
            }
            observatory_progress.empty()
            observatory_rocket.empty()
            observatory_status.empty()
        except Exception as error:
            observatory_progress.empty()
            observatory_rocket.empty()
            observatory_status.empty()
            st.error("Could not retrieve MPC observatory discovery data.")
            st.exception(error)

    observatory_result = st.session_state.get(observatory_result_key)
    if observatory_result is not None:
        observatory_ranking = observatory_result["ranking"]
        failed_count = observatory_result["failed"]
        checked_count = observatory_result["checked"]

        if observatory_ranking.empty:
            st.warning(
                "No MPC-flagged discovery observations with an observatory code "
                "were found in the retrieved records."
            )
        else:
            top_observatories = observatory_ranking.head(15).sort_values(
                "Discoveries", ascending=True
            )

            fig_observatories = px.bar(
                top_observatories,
                x="Discoveries",
                y="Observatory",
                orientation="h",
                text="Discoveries",
                hover_data={"MPC code": True, "Discoveries": True},
                color_discrete_sequence=["#38bdf8"]
            )
            fig_observatories.update_traces(
                textposition="outside",
                cliponaxis=False,
                marker_line_color="#7dd3fc",
                marker_line_width=0.5,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "MPC code: %{customdata[0]}<br>"
                    "Discoveries: %{x:,}<extra></extra>"
                )
            )
            observatory_x_min = 0
            observatory_x_max = max(
                1,
                float(top_observatories["Discoveries"].max()) * 1.15
            )

            observatory_y_min = -0.5
            observatory_y_max = len(top_observatories) - 0.5

            fig_observatories.update_layout(
                height=max(420, 32 * len(top_observatories) + 100),
                template="plotly_dark",
                paper_bgcolor="#080d1b",
                plot_bgcolor="#101a30",
                font=dict(color="#e8eefc", family="Arial"),
                margin=dict(l=20, r=55, t=25, b=35),
                xaxis_title="Number of discovered asteroids",
                yaxis_title="",
                showlegend=False,
                dragmode="pan",
                hoverlabel=dict(
                    bgcolor="#142440",
                    font_color="#ffffff"
                )
            )

            fig_observatories.update_xaxes(
                range=[observatory_x_min, observatory_x_max],
                rangemode="tozero",
                gridcolor="#26385d",
                zerolinecolor="#526987"
            )

            fig_observatories.update_yaxes(
                range=[observatory_y_min, observatory_y_max],
                showgrid=False,
                automargin=True
            )

            fig_observatories = apply_zoom_limits(
                fig_observatories,
                observatory_x_min,
                observatory_x_max,
                observatory_y_min,
                observatory_y_max
            )

            st.plotly_chart(
                fig_observatories,
                use_container_width=True,
                config=PLOTLY_CONFIG,
                key=f"observatory_chart_{int(year)}_{int(month):02d}"
            )
            st.dataframe(
                observatory_ranking,
                use_container_width=True,
                hide_index=True
            )

        successful_lookup_count = checked_count - failed_count
        usable_discovery_count = (
            0 if observatory_ranking.empty
            else int(observatory_ranking["Discoveries"].sum())
        )
        no_record_count = max(0, checked_count - failed_count - usable_discovery_count)
        st.caption(
            f"Objects in selected population: {observatory_expected_count:,} | "
            f"Objects checked: {checked_count:,} | "
            f"Requests that failed: {failed_count:,} | "
            f"No usable MPC discovery record: {no_record_count:,} | "
            f"Usable discovery records: {usable_discovery_count:,}"
        )

    with st.expander("How this ranking is calculated"):
        st.markdown(
            """
            - AstroInfo queries the MPC Observations API using each object's original
              provisional designation, including objects that now have permanent numbers.
            - Discovery observations are identified first by the ADES discovery flag (`disc`); when that field is unavailable, the discovery asterisk in column 13 of the classic MPC 80-column record is used.
            - The observatory is identified by the observation's MPC station code (`stn`) or, in the 80-column fallback, columns 78–80
              and resolved through the MPC Observatory Codes API.
            - Each asteroid is assigned to one discovery station and counted only once.
            - The public observations endpoint provides observation metadata, not the
              original MPC submission timestamp. Therefore, this chart represents the
              observatory in the MPC-flagged discovery record; it should not be interpreted
              as a ranking by the exact time an observation was submitted to MPC.
            - Every object in the selected population is queried. Objects without
              an accessible flagged discovery record are reported separately and are
              not assigned to an observatory in this ranking.
            - MPC recommends keeping API traffic at or below five requests per second.
              AstroInfo spaces observation requests and respects the Retry-After header
              after a rate-limit response to avoid silently losing records during large
              monthly queries.
            """
        )


    #ranking - peryhelium
    st.divider()
    st.header("☀️ Perihelion")

    col1, col2 = st.columns(2)
    with col1:
        show_ranking(df, "Smallest perihelion", "q", True, "AU")
    with col2:
        show_ranking(df, "Largest perihelion", "q", False, "AU")

    #ranking - aphelium

    st.divider()
    st.header("🌌 Aphelion")
    col1, col2 = st.columns(2)

    with col1:
        show_ranking(df, "Smallest aphelion", "Q", True, "AU")
    with col2:
        show_ranking(df,"Largest aphelion", "Q", False, "AU")


    #ranking - magnitudo

    st.divider()
    st.header("✨ Absolute magnitude")
    col1, col2 = st.columns(2)
    with col1:
        show_ranking(df, "Lowest H value", "H", True, "mag")
    with col2:
        show_ranking(df, "Highest H value", "H", False, "mag")


    #dodatkowe parametry

    st.divider()
    st.header("🛰️ Other orbital parameters")
    for field, title, unit in [
        ("a", "Semi-major axis", "AU"),
        ("e", "Eccentricity", ""),
        ("i", "Inclination", "°")
    ]:

        col1, col2 = st.columns(2)
        with col1:
            show_ranking(df, f"{title} - minimum", field, True, unit)
        with col2:
            show_ranking(df, f"{title} - maximum", field, False, unit)


    #histogramy

    st.divider()
    st.header("📊 Orbital parameter distributions")
    tabs = st.tabs([
        "q - Perihelion",
        "Q - Aphelion",
        "H - Absolute magnitude",
        "a - Semi-major axis",
        "e - Eccentricity",
        "i - Inclination"
    ])

    for tab, field in zip(tabs, ORBIT_FIELDS):

        with tab:

            st.subheader(
                FIELD_LABELS[field]
            )

            show_histogram(
                df,
                field
            )


    #zalezność q-Q

    st.divider()
    st.header(
        "🌠 Perihelion–aphelion relationship")
    show_scatter_plot(df)


    #zalezność i-a

    st.divider()
    st.header("Inclination vs. semi-major axis")
    show_orbital_relationship_plot(
        df,
        x_field="a",
        y_field="i",
        x_title="Semi-major axis a [AU]",
        y_title="Inclination i [°]",
        chart_key="scatter_i_a"
    )


   #zależnosć e-a

    st.divider()
    st.header("Eccentricity vs. semi-major axis")
    show_orbital_relationship_plot(
        df,
        x_field="a",
        y_field="e",
        x_title="Semi-major axis a [AU]",
        y_title="Eccentricity e",
        chart_key="scatter_e_a"
    )


    #katalog planetoid

    st.divider()

    st.header(
        "📋 Asteroid catalogue"
    )

    search = st.text_input(
        "Search by provisional designation, numbered designation or name"
    )

    table = df.copy()

    if search:
        #lokalne wyszukiwanie objects z miesiąca (po primary design)
        search_term = search.strip().strip("() ")

        mask = (
            table["designation"]
            .astype(str)
            .str.contains(search_term, case=False, na=False, regex=False)
            |
            table["permid"]
            .astype(str)
            .str.contains(search_term, case=False, na=False, regex=False)
            |
            table["name"]
            .astype(str)
            .str.contains(search_term, case=False, na=False, regex=False)
        )
        table = table[mask]

        #MPC Explorer-style - gdy wyszukiwanie obejmie secondary design, wyświetli się ten sam obj
        #co przy wyszukaniu primary (szukanie spoza month)
        secondary_row = get_secondary_month_search_result(
            search_term,
            int(year),
            int(month)
        )
        if secondary_row is not None:
            same_object = (
                table["designation"].astype(str).eq(
                    str(secondary_row["designation"])
                ).any()
                if not table.empty else False
            )
            if not same_object:
                table = pd.concat(
                    [table, pd.DataFrame([secondary_row])],
                    ignore_index=True
                )

    if "secondary_designations" not in table.columns:
        table["secondary_designations"] = ""

    visible_table = table.drop(
        columns=[column for column in table.columns if column.startswith("_profile_")],
        errors="ignore"
    ).rename(columns={"epoch": "JPL epoch (JD TDB)"})
    st.dataframe(
        visible_table,
        use_container_width=True,
        hide_index=True,
        height=550
    )

    st.caption(
        f"Objects displayed: {len(table):,} "
        f"of {len(df):,}."
    )

    with st.expander("Open asteroid profile from the catalogue"):
        show_asteroid_profile(
            table,
            key_prefix="catalogue_asteroid_profile"
        )


    #export do CSV

    st.divider()

    st.header("⬇️ Data export")

    csv_filtered = visible_table.to_csv(
        index=False
    ).encode("utf-8-sig")

    csv_all = all_df.drop(
        columns=[column for column in all_df.columns if column.startswith("_profile_")],
        errors="ignore"
    ).to_csv(
        index=False
    ).encode("utf-8-sig")

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            "Download filtered data (CSV)",
            data=csv_filtered,
            file_name=f"AstroInfo_{year}_{month:02d}_filtered.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:
        st.download_button(
            "Download the full monthly catalogue (CSV)",
            data=csv_all,
            file_name=f"AstroInfo_{year}_{month:02d}_all.csv",
            mime="text/csv",
            use_container_width=True
        )


    #metodologia

    st.divider()
    with st.expander("Methodology and data sources"):
        st.markdown("""
        **Minor Planet Center (MPC)**

        - List of asteroids discovered in the selected month.
        - Provisional designations.
        - Available orbital parameters.

        **MPC class filters**

        - Standard classes are retrieved from the official MPC List API.
          Additional populations use orbital data from the NASA/JPL SBDB.
        - All objects discovered in the selected month are included by default.
        - Multiple classes can be selected at the same time; their results are combined.
        - Categories may overlap. For example, TNOs are also part of the broader
          outer Solar System population.
        - The “Distant Objects / Outer Solar System” filter corresponds to the MPC
          `outers` list; TNOs also have a separate `tnos` list.
        - Centaurs are identified using the JPL orbit class `CEN`.
        - Hildas, Hungarias, and Phocaeas are selected using approximate ranges
          of semi-major axis, eccentricity, and inclination. For Hildas, the filter
          identifies candidates in the 3:2 resonance region with Jupiter; confirming
          resonance requires dynamical analysis.

        **MPC Observations and Observatory Codes APIs**

        - MPC-flagged discovery observations (`disc`) are used to identify the discovery station.
        - Observatory codes (`stn`) are resolved to registered observatory names.
        - Each object is counted once, using its original provisional designation.
        - The public API does not expose the original submission timestamp; the ranking
          is based on the official discovery flag, not submission-time ordering.

        **NASA/JPL Small-Body Database**

        - Bulk retrieval of orbital parameters.
        - Matching by provisional designation or asteroid number.
        - Filling in missing values.
        - The SBDB Query API returns asteroid osculating elements at the standard
          MPC epoch by default. AstroInfo now retrieves the epoch field (Julian
          Date, TDB) for each JPL match; the epoch is object-specific, not one
          common date for the whole monthly catalogue. The main catalogue keeps
          its existing MPC-first values; the individual asteroid profile uses a
          complete JPL element set corresponding to the displayed JPL epoch.

        **Analysed parameters**

        - `q`- perihelion distance [AU].
        - `Q`- aphelion distance [AU].
        - `H`- absolute magnitude [mag].
        - `a`- semi-major axis [AU].
        - `e`- eccentricity.
        - `i`- inclination [°].

        The MPC catalogue is the basis of the discovery catalogue. Parameters
        retrieved from the MPC take precedence over values from JPL.

        Missing values are supplemented using matched JPL records. Not every
        object necessarily has a complete set of parameters.

        Histograms use equal-width numerical bins, arranged in ascending order
        from left to right.

        Bins are left-closed, for example, 5–10 means 5 ≤ x < 10.

        The month is determined from the half-month code in the MPC provisional
        designation, not from the publication date or the date when a number was assigned.
        """)

with orbit_tab:

    st.title("🌌 Orbit Viewer")
    st.markdown(
        "Visualization of the spatial geometry of asteroid orbits "
        "against a fixed reference frame consisting of the Sun and planets."
    )

    st.info(
        "The Sun and the orbits of all eight planets are always visible as a reference frame. "
        "Control asteroid visibility using the class filters and the individual-object "
        "search. Clicking the legend does not hide orbits."
    )

    #generowanie orbit 3d - tylko jedno źródło orbital elements (JPL)
    profile_element_map = {
        "a": "_profile_a",
        "e": "_profile_e",
        "i": "_profile_i",
        "Omega": "_profile_Omega",
        "omega": "_profile_omega",
    }

    available_orbits = df.copy()
    missing_profile_columns = [
        source for source in profile_element_map.values()
        if source not in available_orbits.columns
    ]

    if missing_profile_columns:
        st.warning(
            "The dataset does not contain the complete JPL solution fields "
            "required for a scientifically consistent 3D orbit. The Orbit "
            "Viewer will not substitute MPC catalogue values."
        )
        for field in profile_element_map:
            available_orbits[field] = np.nan
    else:
        for field, source_field in profile_element_map.items():
            available_orbits[field] = pd.to_numeric(
                available_orbits[source_field], errors="coerce"
            )

    required_orbit_fields = list(profile_element_map)
    available_orbits = available_orbits.dropna(
        subset=required_orbit_fields
    ).copy()

    #nie uwzględniam orbit komet (hyperbolic i parabolic orbits) - ograniczenie
    valid_mask = (
        available_orbits["a"].gt(0)
        & available_orbits["e"].ge(0)
        & available_orbits["e"].lt(1)
    )
    available_orbits = available_orbits[valid_mask].copy()

    missing_count = len(df) - len(available_orbits)

    if available_orbits.empty:
        st.warning(
            "The current dataset contains no objects with all the "
            "orbital elements required for 3D visualisation "
            "(a, e, i, Ω, ω)."
        )
    else:
        st.caption(
            f"Objects in the current set: **{len(df):,}** | "
            f"Available for visualisation: **{len(available_orbits):,}** | "
            f"Excluded: **{missing_count:,}**"
        )
        st.caption(
            "Orbital geometry uses the complete NASA/JPL SBDB solution "
            "(a, e, i, Ω, ω) from a single record and its associated epoch. "
            "MPC-preferred catalogue values are not mixed into these curves."
        )

        controls_left, controls_right = st.columns(2)

        with controls_left:
            st.caption("The Sun and the orbits of all eight planets form a fixed reference frame.")

            color_by_class = st.checkbox(
                "Colour orbits by JPL class",
                value=True,
                key="orbit_color_by_class"
            )

        with controls_right:
            points_per_orbit = st.slider(
                "Curve resolution (points per orbit)",
                min_value=40,
                max_value=240,
                value=100,
                step=20,
                key="orbit_points_per_curve",
                help=(
                    "A higher number of points produces smoother curves, "
                    "but increases the browser workload."
                )
            )

            limit_orbits = st.checkbox(
                "Limit the number of plotted orbits",
                value=False,
                key="orbit_limit_enabled"
            )

        selected_orbits = available_orbits.copy()

        if limit_orbits:
            max_count = len(available_orbits)
            display_limit = st.slider(
                "Maximum number of orbits",
                min_value=1,
                max_value=max_count,
                value=min(500, max_count),
                step=max(1, min(100, max_count // 100 or 1)),
                key="orbit_display_limit"
            )
            selected_orbits = available_orbits.head(display_limit).copy()
            st.caption(
                f"Displayed subset: {len(selected_orbits):,} "
                f"of {len(available_orbits):,} available orbits."
            )

        #filtrowanie JPL classes - przy przefiltrowanym katalogu
        known_classes = sorted({
            classify_orbit_for_plot(value)
            for value in selected_orbits["jpl_class"].tolist()
        })

        chosen_plot_classes = st.multiselect(
            "Additional JPL class filter for the plot",
            options=known_classes,
            default=known_classes,
            key="orbit_jpl_class_filter",
            help=(
                "This filter applies to the visualisation only. "
                "The main catalogue filters remain in the sidebar."
            )
        )

        selected_orbits = selected_orbits[
            selected_orbits["jpl_class"].apply(classify_orbit_for_plot).isin(
                chosen_plot_classes
            )
        ].copy()

        #wykluczanie pojedynczych minor planets z orbit viewera

        if not selected_orbits.empty:
            object_labels = {}
            for row in selected_orbits.itertuples(index=False):
                object_row = pd.Series(row._asdict())
                internal_designation = str(row.designation)
                label = get_display_object_label(object_row)
                object_labels[label] = internal_designation

            label_to_designation = {label: designation for label, designation in object_labels.items()}
            designation_to_label = {designation: label for label, designation in label_to_designation.items()}

            excluded_object_labels = st.multiselect(
                "Exclude individual asteroids (search by designation or name)",
                options=list(object_labels.keys()),
                default=[],
                key="orbit_excluded_objects",
                help=(
                    "Start typing a provisional designation, asteroid number, or name. "
                    "Selected objects will be excluded from the plot; the Sun and planets will remain visible."
                )
            )
            excluded_designations = {
                label_to_designation[label] for label in excluded_object_labels
            }
            if excluded_designations:
                selected_orbits = selected_orbits[
                    ~selected_orbits["designation"].astype(str).isin(excluded_designations)
                ].copy()
                st.caption(f"Individual objects excluded: {len(excluded_designations):,}.")

        if selected_orbits.empty:
            st.warning("No objects remain after applying the additional JPL filter.")
        else:
            with st.spinner(
                f"Calculating {len(selected_orbits):,} orbits..."
            ):
                orbit_fig, plotted_count = create_orbit_visualization(
                    selected_orbits,
                    points_per_orbit=points_per_orbit,
                    color_by_class=color_by_class
                )

            render_3d_orbit_with_export(
    orbit_fig,
    filename=f"AstroInfo_orbits_{year}_{month:02d}",
    height=740,
    export_width=1800,
    export_height=1400,
    export_scale=2
)

            metric1, metric2, metric3 = st.columns(3)
            metric1.metric("Orbits plotted", f"{plotted_count:,}")
            metric2.metric(
                "Objects with complete orbital elements",
                f"{len(available_orbits):,}"
            )
            metric3.metric(
                "Excluded objects",
                f"{missing_count:,}"
            )

            with st.expander("Table of objects included in the plot"):
                orbit_table = selected_orbits.copy()
                if "jpl_class" in orbit_table.columns:
                    orbit_table["Orbital class"] = orbit_table[
                        "jpl_class"
                    ].apply(classify_orbit_for_plot)

                orbit_table_columns = [
                    column for column in [
                        "designation", "name", "Orbital class",
                        "a", "e", "i", "Omega", "omega", "epoch"
                    ]
                    if column in orbit_table.columns
                ]
                orbit_table = orbit_table.rename(
                    columns={"epoch": "JPL epoch (JD TDB)"}
                )
                orbit_table_columns = [
                    "JPL epoch (JD TDB)" if column == "epoch" else column
                    for column in orbit_table_columns
                ]
                st.dataframe(
                    orbit_table[orbit_table_columns],
                    use_container_width=True,
                    hide_index=True
                )


    with st.expander("Orbital visualisation methodology"):
        st.markdown(
            """
            - Each asteroid orbit is constructed exclusively from the complete
              `a`, `e`, `i`, `Ω`, and `ω` set returned together by the NASA/JPL
              SBDB Query API for that object. The associated JPL epoch is retained.
            - MPC-preferred values used elsewhere in the catalogue are not mixed
              with JPL elements when calculating or drawing a 3D orbit.
            - The parameters `Ω` (longitude of the ascending node) and `ω`
              (argument of perihelion) define the orientation of an orbit in space.
            - The curves show the geometric shapes of Keplerian orbits, not the
              current positions of objects along those orbits.
            - This is not an n-body simulation or an orbital propagation over time.
            - Planetary orbits are illustrative and serve only as reference points.
              They should not be treated as precise ephemerides, nor should their
              orientations be compared with asteroid elements without accounting
              for the epoch and reference frame.
            - This version plots closed elliptical orbits (`a > 0`, `0 ≤ e < 1`).
              Objects with parabolic or hyperbolic orbits, or incomplete data,
              are omitted.
            - Orbits are grouped into Plotly traces by JPL class to reduce the
              number of plot elements and improve performance.
            """
        )


st.caption(
    "AstroInfo | MPC + NASA/JPL SBDB | Python + Streamlit + Plotly"
)

#about me

with about_tab:

    st.divider()

    st.header("👩‍🚀 About Me")

    with st.container(border=True):

        st.markdown(
            """
            <div style="
                color: #ffffff;
                font-size: 28px;
                font-weight: 700;
                margin-bottom: 5px;
            ">
                Maria Wicher
            </div>

            <div style="
                color: #7dd3fc;
                font-size: 14px;
                margin-bottom: 20px;
            ">
                AstroInfo Creator | Astronomy Enthusiast | Citizen Scientist | Science Communicator | Asteroid Hunter
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            """
            I am a high-school student and citizen scientist from Poland
            with a strong interest in astronomy, planetary geology,
            and the exploration of the Solar System.

            My scientific interests focus particularly on minor planets,
            asteroid research, planetary defense, astrobiology,
            and the application of data analysis to astronomical research.

            **AstroInfo** is an independent project I created to explore
            the population of minor planets discovered in a selected period.
            By combining data from the Minor Planet Center (MPC) and
            NASA/JPL Small-Body Database, the application provides tools
            for statistical analysis, orbital parameter exploration,
            and three-dimensional visualization of asteroid orbits.

            I developed AstroInfo to make astronomical data easier to
            explore while improving my programming and scientific
            data-analysis skills.
            """
        )

        st.divider()

        st.markdown("**Scientific interests**")

        interests = [
            "Astronomy",
            "Planetary Science",
            "Planetary Defense",
            "Astrobiology",
            "Astronomical Data Analysis",
            "Space Exploration"
        ]

        interest_columns = st.columns(3)

        for index, interest in enumerate(interests):
            with interest_columns[index % 3]:
                st.markdown(
                    f"""
                    <div style="
                        background-color: #1e3556;
                        border: 1px solid #365477;
                        border-radius: 20px;
                        padding: 9px 12px;
                        margin: 5px 0;
                        text-align: center;
                        color: #bae6fd;
                        font-size: 12px;
                    ">
                        {interest}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        st.markdown(
            """
            <div style="
                color: #7dd3fc;
                font-size: 14px;
                font-style: italic;
                margin-top: 20px;
                text-align: center;
            ">
                Exploring the Solar System, one asteroid at a time.
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("---")

    st.markdown("### Connect with me")

    st.markdown(
        """
        <p style="color: #AAB4C8; margin-top: -8px;">
            Find me online and follow my scientific activities.
        </p>
        """,
        unsafe_allow_html=True
    )

    social_col1, social_col2, social_col3 = st.columns(3)

    with social_col1:
        st.link_button(
            "ORCID ↗",
            "https://orcid.org/0009-0005-9572-9164",
            use_container_width=True
        )

    with social_col2:
        st.link_button(
            "X ↗",
            "https://x.com/RoksolanaKot",
            use_container_width=True
        )

    with social_col3:
        st.link_button(
            "Facebook ↗",
            "https://www.facebook.com/profile.php?id=100011454534281&locale=pl_PL",
            use_container_width=True
        )