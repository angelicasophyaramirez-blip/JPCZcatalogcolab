"""WeatherNext 2 single-member atlas, also embedded in standalone Notebook 36.

No credentials, remote listings, or forecast fields are loaded at import time.
Build the notebook with tools/build_weathernext_notebook.py after editing this file.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import hashlib
import html
import json
import re
import gc

import numpy as np
import pandas as pd
import xarray as xr


LEAD_HOURS = (24, 120, 240)
DATE_COLUMNS = ("event_start", "event_end", "event_peak")
ARCHIVE_ROOT = "weathernext/weathernext_2_0_0/zarr"
SCHEMA_VERSION = 2
PLOT_STYLE_VERSION = 4
VORTEX_LABEL_SCHEME = "notebook35_vortex_screen_v3"
WN2_PRESSURE_LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
EARTH_RADIUS_M = 6371000.0
EARTH_OMEGA_S1 = 7.292115e-5
STANDARD_GRAVITY = 9.80665
KAPPA = 2.0 / 7.0
DERIVED_FIELDS = {"divergence", "ertel_pv"}
# The historical merged stores omit variable-level units. Use the published WN2
# schema only for known variables with ABSENT units; never override declared units.
WN2_SCHEMA_UNITS = {
    "geopotential": "m2 s-2", "u_component_of_wind": "m s-1",
    "v_component_of_wind": "m s-1", "temperature": "K",
    "specific_humidity": "kg kg-1", "vertical_velocity": "Pa s-1",
    "mean_sea_level_pressure": "Pa", "2m_temperature": "K",
    "sea_surface_temperature": "K", "total_precipitation_6hr": "m",
    "10m_u_component_of_wind": "m s-1", "10m_v_component_of_wind": "m s-1",
    "100m_u_component_of_wind": "m s-1", "100m_v_component_of_wind": "m s-1",
}
POLYGONS = {
    "JPCZ polygon": [(129.5, 41.0), (136.0, 37.4), (134.5, 35.8), (128.8, 38.0)],
    "Coastal wedge": [(133.05, 35.55), (136.05, 35.55), (139.55, 39.00), (139.55, 42.55)],
}
DOMAINS = {
    "Circulation (110–160°E, 25–60°N)": (110., 160., 25., 60.),
    "Notebook 35 region (125–145°E, 33–47°N)": (125., 145., 33., 47.),
}


@dataclass(frozen=True)
class FieldSpec:
    key: str
    label: str
    variables: tuple[str, ...]
    units: str
    palette: str
    limits: tuple[float, float]
    level: int | None = None
    conversion: str = "identity"

    @property
    def title(self):
        return f"{self.level}-hPa {self.label}" if self.level is not None else self.label


FIELD_PRESETS = {
    "u": FieldSpec("u", "eastward wind component", ("u_component_of_wind",), "m s⁻¹", "RdBu_r", (-30, 30), 925, "wind_component"),
    "v": FieldSpec("v", "northward wind component", ("v_component_of_wind",), "m s⁻¹", "RdBu_r", (-30, 30), 925, "wind_component"),
    "geopotential": FieldSpec("geopotential", "geopotential", ("geopotential",), "m² s⁻²", "viridis", (45000, 60000), 500, "geopotential"),
    "height": FieldSpec("height", "geopotential height", ("geopotential",), "m", "viridis", (4800, 6000), 500, "height"),
    "winds": FieldSpec("winds", "winds", ("u_component_of_wind", "v_component_of_wind"), "m s⁻¹", "YlGnBu", (0, 30), 925, "wind"),
    "divergence": FieldSpec("divergence", "horizontal divergence (derived)", ("u_component_of_wind", "v_component_of_wind"), "10⁻⁵ s⁻¹", "RdBu_r", (-10, 10), 925, "divergence"),
    "ertel_pv": FieldSpec("ertel_pv", "Ertel PV (derived)", ("temperature", "u_component_of_wind", "v_component_of_wind"), "PVU", "RdBu_r", (-2, 2), 1000, "ertel_pv"),
    "temperature": FieldSpec("temperature", "temperature", ("temperature",), "°C", "coolwarm", (-40, 20), 850, "temperature"),
    "humidity": FieldSpec("humidity", "specific humidity", ("specific_humidity",), "g kg⁻¹", "YlGnBu", (0, 10), 925, "humidity"),
    "vertical_velocity": FieldSpec("vertical_velocity", "vertical velocity", ("vertical_velocity",), "Pa s⁻¹", "RdBu_r", (-1, 1), 700),
    "mslp": FieldSpec("mslp", "mean sea-level pressure", ("mean_sea_level_pressure",), "hPa", "viridis", (980, 1040), None, "pressure"),
    "t2m": FieldSpec("t2m", "2-m temperature", ("2m_temperature",), "°C", "coolwarm", (-20, 20), None, "temperature"),
    "winds10m": FieldSpec("winds10m", "10-m winds", ("10m_u_component_of_wind", "10m_v_component_of_wind"), "m s⁻¹", "YlGnBu", (0, 25), None, "wind"),
    "precipitation": FieldSpec("precipitation", "preceding 6-h precipitation", ("total_precipitation_6hr",), "mm / 6 h", "YlGnBu", (0, 30), None, "precipitation"),
}


def utc_naive(value):
    """Use timezone-free UTC for xarray; never interpret a timestamp as local time."""
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("Missing UTC timestamp.")
    return stamp.tz_localize("UTC").tz_localize(None) if stamp.tzinfo is None else stamp.tz_convert("UTC").tz_localize(None)


def iso_utc(value):
    return utc_naive(value).isoformat() + "Z"


def vortex_classification(record):
    """Use completed event-screen results; legacy manual case labels are unrelated."""
    status = str(record.get("vortex_scan_status", record.get("status", "not_scanned"))).strip().lower()
    if status == "ambiguous":
        return "Vortex status ambiguous"
    if status in {"unavailable", "failed", "error"}:
        return "Vortex status unavailable"
    if status != "complete":
        return "Vortex not checked"
    value = record.get("vortex_detected")
    if isinstance(value, (bool, np.bool_)):
        detected = bool(value)
    elif isinstance(value, (int, float, np.integer, np.floating)) and pd.notna(value) and value in (0, 1):
        detected = bool(value)
    elif isinstance(value, str) and value.strip().lower() in {"true", "false", "0", "1"}:
        detected = value.strip().lower() in {"true", "1"}
    else:
        return "Vortex status unknown"
    return "Vortex" if detected else "Non-vortex"


def vortex_plot_label(record):
    """Display completed positive/negative screens, retaining unknown associations."""
    classification = vortex_classification(record)
    if classification == "Vortex":
        return "Vortex-associated"
    if classification == "Non-vortex":
        return "Non-vortex-associated"
    return "Unknown vortex association"


def vortex_label_metadata(record):
    label = vortex_classification(record)
    detected = True if label == "Vortex" else False if label == "Non-vortex" else None
    return {"vortex_classification": label, "vortex_plot_label": vortex_plot_label(record),
            "vortex_scan_status": str(record.get("vortex_scan_status", "not_scanned")),
            "vortex_detected": detected, "vortex_label_scheme": VORTEX_LABEL_SCHEME,
            "vortex_label_source": str(record.get("vortex_label_source", "saved Notebook 35 event metadata")),
            "vortex_screen_signature": str(record.get("vortex_screen_signature", ""))}


def refresh_vortex_labels(frame, review_dir):
    """Mirror Notebook 35's per-event JSON cache under its active screen signature.

    The inventory CSV can predate a scan. The JSON event records are what Notebook
    35 uses in its event dropdown, so they take precedence, without rerunning scans.
    """
    frame, root = frame.copy(), Path(review_dir) / "vortex_screen"
    active = root / "active_screen.json"
    folder, issue = None, None
    if active.exists():
        try:
            signature = json.loads(active.read_text())["signature"]
            if not isinstance(signature, str) or not re.fullmatch(r"[0-9a-f]{16}", signature):
                raise ValueError("Invalid active vortex-screen signature.")
            folder = root / signature
        except (ValueError, KeyError, OSError, TypeError):
            issue = "unavailable"
    else:
        folders = [p for p in root.glob("*") if p.is_dir() and re.fullmatch(r"[0-9a-f]{16}", p.name)]
        if len(folders) == 1:
            folder = folders[0]
        elif len(folders) > 1:
            issue = "ambiguous"
    records = []
    for _, row in frame.iterrows():
        record = row.to_dict()
        if issue:
            record.update(vortex_scan_status=issue, vortex_detected=None,
                          vortex_label_source="Refresh catalog in updated Notebook 35 to identify its active screen.")
        elif folder is not None:
            path = folder / ("event_" + hashlib.sha256(str(row.review_key).encode()).hexdigest()[:20] + ".json")
            record.update(vortex_scan_status="not_scanned", vortex_detected=None,
                          vortex_label_source=str(path), vortex_screen_signature=folder.name)
            if path.exists():
                try:
                    saved = json.loads(path.read_text())
                    if (not isinstance(saved, dict) or saved.get("status") != "complete" or saved.get("review_key") != row.review_key
                            or saved.get("signature") != folder.name):
                        raise ValueError("Vortex record identity, signature, or completion status does not match.")
                    record.update(vortex_scan_status="complete", vortex_detected=saved.get("vortex_detected"))
                except (ValueError, OSError):
                    record.update(vortex_scan_status="unavailable", vortex_detected=None)
        else:
            record["vortex_label_source"] = "saved Notebook 35 inventory; no event cache folder found"
        records.append(vortex_label_metadata(record))
    updates = pd.DataFrame(records, index=frame.index)
    for column in updates:
        frame[column] = updates[column]
    return frame


def nearest_start_date_time(start):
    """Nearest 00/06/12/18 on the SAME UTC date; equal distances choose earlier."""
    start = utc_naive(start)
    choices = [start.normalize() + pd.Timedelta(hours=h) for h in (0, 6, 12, 18)]
    return min(choices, key=lambda value: (abs(value - start), value))


def normalise_catalog(frame):
    frame = frame.copy()
    for column in DATE_COLUMNS:
        if column not in frame:
            raise ValueError(f"Catalog is missing {column}; use Notebook 35's current merged catalog.")
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="raise").dt.tz_localize(None)
        if frame[column].isna().any():
            raise ValueError(f"Missing timestamps in {column}.")
    if ((frame.event_end < frame.event_start) | (frame.event_peak < frame.event_start)
            | (frame.event_peak > frame.event_end)).any():
        raise ValueError("Each event must satisfy start ≤ peak ≤ end.")
    frame["review_key"] = frame[list(DATE_COLUMNS)].apply(lambda row: "|".join(t.isoformat() for t in row), axis=1)
    if frame.review_key.duplicated().any():
        raise ValueError("Duplicate event start/end/peak identities in catalog.")
    frame = frame.sort_values("event_peak").reset_index(drop=True)
    numbers = pd.to_numeric(frame.get("event_number", pd.Series(index=frame.index, dtype=float)), errors="coerce")
    valid = numbers.notna().all() and numbers.gt(0).all() and numbers.eq(numbers.round()).all() and numbers.is_unique
    frame["event_number"] = numbers.astype(int) if valid else np.arange(1, len(frame) + 1)
    span = (frame.event_end - frame.event_start) / pd.Timedelta(hours=1) + 1
    duration = pd.to_numeric(frame.get("episode_span_hours", frame.get("duration_hours", span)), errors="coerce")
    frame["event_duration_hours"] = duration.where(duration.gt(0)).fillna(span)
    frame["target_valid_time"] = frame.event_start.map(nearest_start_date_time)
    frame["onset_offset_hours"] = (frame.target_valid_time - frame.event_start) / pd.Timedelta(hours=1)
    if "event_peak_D_1e5_s-1" not in frame:
        frame["event_peak_D_1e5_s-1"] = pd.to_numeric(frame.get("event_peak_D_s-1", np.nan), errors="coerce") * 1e5
    return frame


def read_catalog(catalog_path, review_dir, study_start="2023-01-01", study_end=None):
    """Read original inventory; merge reviews only on exact event windows."""
    catalog_path, review_dir = Path(catalog_path), Path(review_dir)
    if not catalog_path.exists():
        raise FileNotFoundError(f"Current catalog not found: {catalog_path}. Check the Drive path used in Notebook 35.")
    catalog = normalise_catalog(pd.read_csv(catalog_path))
    raw_path = catalog_path.parent / "jpcz_catalog_ndjf.csv"
    if raw_path.exists():
        raw = normalise_catalog(pd.read_csv(raw_path))
        missing = [r.event_start for r in raw.itertuples() if not
                   ((catalog.event_start <= r.event_start) & (catalog.event_end >= r.event_end)).any()]
        if missing:
            raise ValueError(f"Merged catalog omits {len(missing)} saved raw fragments. Refresh it with Notebook 06, as in Notebook 35.")
    for filename in ("current_catalog_review_inventory.csv", "case_review_labels.csv"):
        path = review_dir / filename
        if not path.exists():
            continue
        saved = pd.read_csv(path)
        if all(c in saved for c in DATE_COLUMNS):
            for column in DATE_COLUMNS:
                saved[column] = pd.to_datetime(saved[column], utc=True, errors="raise").dt.tz_localize(None)
            saved["review_key"] = saved[list(DATE_COLUMNS)].apply(lambda row: "|".join(t.isoformat() for t in row), axis=1)
        if "review_key" not in saved:
            continue
        columns = [c for c in saved if c.startswith("historical_") or c in
                   ("case_label", "case_notes", "vortex_detected", "vortex_scan_status")]
        if saved.review_key.duplicated().any():
            raise ValueError(f"Duplicate event identities in {path}; resolve before joining reviews.")
        saved = saved.set_index("review_key")
        for column in columns:
            mapped = catalog.review_key.map(saved[column])
            catalog[column] = mapped.combine_first(catalog[column]) if column in catalog else mapped
    catalog = refresh_vortex_labels(catalog, review_dir)
    start = utc_naive(study_start)
    included = catalog.event_start.ge(start)
    reasons = pd.Series("included", index=catalog.index)
    reasons.loc[~included] = "before configured study start (training cutoff unverified)"
    if study_end:
        after = catalog.event_start.ge(utc_naive(study_end))
        included &= ~after
        reasons.loc[after] = "at/after configured study end (exclusive)"
    report = catalog.copy()
    report["selection_status"] = reasons
    report["training_cutoff_status"] = "operational archive training cutoff not verified"
    report["forecast_availability"] = "not checked; use WN2 access check for each event"
    return catalog.loc[included].copy(), report


def forecast_requests(row, *, lead_hours=None):
    target = nearest_start_date_time(row["event_start"])
    return pd.DataFrame([{
        "lead_hours": lead, "lead_days": lead // 24,
        "init_time": target - pd.Timedelta(hours=lead), "valid_time": target,
        "event_start": utc_naive(row["event_start"]),
        "onset_offset_hours": (target - utc_naive(row["event_start"])) / pd.Timedelta(hours=1),
    } for lead in (LEAD_HOURS if lead_hours is None else lead_hours)])


class GoogleCloudArchive:
    """Metadata-first discovery of WN2 runs, without recursive archive downloads."""
    def __init__(self, credentials, project_id="", root=ARCHIVE_ROOT, overrides=None, *, lazy_indexing=False, input_cache_dir=None):
        import gcsfs
        self.root = root.removeprefix("gs://").rstrip("/")
        if self.root != ARCHIVE_ROOT:
            raise ValueError("Use the WN2 ensemble archive root; do not use /success or the mean archive.")
        self.storage_options = {"token": credentials}
        if project_id.strip():
            self.storage_options["project"] = project_id.strip()
        self.fs = gcsfs.GCSFileSystem(**self.storage_options)
        self.lazy_indexing = lazy_indexing
        self.input_cache_dir = Path(input_cache_dir) if input_cache_dir else None
        self.overrides = {iso_utc(k): str(v).removeprefix("gs://").rstrip("/") for k, v in (overrides or {}).items()}
        self.listings = {}
        self.datasets = {}
        self.resolved = {}

    def _list(self, path):
        if path not in self.listings:
            self.listings[path] = self.fs.ls(path, detail=False)
        return self.listings[path]

    def _is_store(self, path):
        return self.fs.exists(path + "/zarr.json") or self.fs.exists(path + "/.zgroup")

    def resolve(self, init_time):
        init_time = utc_naive(init_time)
        identity = iso_utc(init_time)
        if identity in self.resolved:
            return self.resolved[identity]
        if identity in self.overrides:
            candidates = [self.overrides[identity]]
        else:
            partitions = []
            for path in self._list(self.root):
                match = re.fullmatch(r"(\d{4})_to_(\d{4}|present)", path.rstrip("/").rsplit("/", 1)[-1])
                if match and int(match[1]) <= init_time.year <= (9999 if match[2] == "present" else int(match[2])):
                    partitions.append(path.rstrip("/"))
            prefix = init_time.strftime("%Y%m%d_%Hhr")
            candidates = []
            for partition in partitions:
                historical = partition + "/predictions.zarr"
                if self._is_store(historical):
                    # Labels such as 2022_to_2023 use an exclusive upper boundary.
                    # Inspect the actual initialization coordinate, not the label.
                    if contains_initialization(self.open(historical), init_time):
                        candidates.append(historical)
                    continue
                for path in self._list(partition):
                    name = path.rstrip("/").rsplit("/", 1)[-1]
                    if name.startswith(prefix + "_") or name == prefix:
                        candidates.append(path.rstrip("/") + "/predictions.zarr")
        stores = sorted({path for path in candidates if self._is_store(path)})
        if not stores:
            raise FileNotFoundError(f"No WN2 store contains exact initialization {identity}. "
                                    "Checked historical period stores and dated run folders; no other run was substituted.")
        if len(stores) != 1:
            raise ValueError(f"Multiple WN2 stores for {identity}: {stores}. Set RUN_OVERRIDES to an explicit store.")
        if not stores[0].startswith(self.root + "/"):
            raise ValueError("Run overrides must remain within the WN2 ensemble archive.")
        self.resolved[identity] = stores[0]
        return stores[0]

    def open(self, store):
        if store not in self.datasets:
            # xarray/zarr construct an async-capable fsspec store from this URL.
            ds = xr.open_zarr("gs://" + store, storage_options=self.storage_options,
                              chunks=None if self.lazy_indexing else {}, consolidated=None)
            if "sample" not in ds.coords or "sample" not in ds.dims:
                ds.close()
                raise ValueError("Expected the member-resolved WN2 sample coordinate, not ensemble-mean data.")
            # Keep only a few metadata handles; fields remain lazy.
            if len(self.datasets) >= 4:
                self.datasets.pop(next(iter(self.datasets))).close()
            self.datasets[store] = ds
        return self.datasets[store]

    def run(self, init_time):
        store = self.resolve(init_time)
        return store, canonical_run(self.open(store), init_time)

    def clear(self):
        for ds in self.datasets.values():
            ds.close()
        self.datasets.clear()
        self.listings.clear()
        self.resolved.clear()
        self.fs.invalidate_cache()


def contains_initialization(ds, init_time):
    init_time = utc_naive(init_time)
    if "prediction_timedelta" in ds.dims and "time" in ds.coords:
        if not np.issubdtype(ds.time.dtype, np.datetime64):
            raise ValueError("Historical WN2 time must decode to initialization datetimes.")
        return np.datetime64(init_time, "ns") in ds.time.values
    if "init_time" in ds.coords and ds.init_time.size == 1:
        return utc_naive(ds.init_time.values.reshape(-1)[0]) == init_time
    raise ValueError("Unrecognized WN2 initialization-coordinate layout.")


def canonical_run(ds, init_time):
    """Normalize historical and per-run layouts without loading forecast fields."""
    init_time = utc_naive(init_time)
    if not contains_initialization(ds, init_time):
        raise ValueError(f"Store does not contain exact initialization {iso_utc(init_time)}.")
    if "prediction_timedelta" in ds.dims:
        run = ds.sel(time=np.datetime64(init_time, "ns"), drop=True)
        if not np.issubdtype(run.prediction_timedelta.dtype, np.timedelta64):
            raise ValueError("Historical prediction_timedelta must decode to timedeltas.")
        run = run.rename({"prediction_timedelta": "time"})
        if "lead_time_secs" in run.coords:
            expected = run.time.values / np.timedelta64(1, "s")
            if not np.array_equal(run.lead_time_secs.values, expected):
                raise ValueError("Historical lead_time_secs disagrees with prediction_timedelta.")
        run = run.assign_coords(init_time=np.datetime64(init_time, "ns"),
                                datetime=("time", np.datetime64(init_time, "ns") + run.time.values))
        layout = "historical_period_store"
    else:
        run, layout = ds, "dated_run_store"
    run = run.copy(deep=False)
    run.attrs = {**run.attrs, "source_layout": layout}
    for name in run.data_vars:
        attrs = dict(run[name].attrs)
        if not attrs.get("units") and name in WN2_SCHEMA_UNITS:
            attrs.update(units=WN2_SCHEMA_UNITS[name],
                         units_source="official WN2 schema; absent from source variable attributes")
        else:
            attrs["units_source"] = "source variable attributes"
        run[name].attrs = attrs
    return run


def select_forecast(ds, init_time, lead_hours, member, variables, level, domain, *, level_stencil=None):
    """Select an exact lead, level, and region, keeping all samples when member is None."""
    required = {"sample", "time", "lat", "lon", "init_time"}
    if not required.issubset(ds.coords):
        raise ValueError(f"WN2 schema missing coordinates: {sorted(required - set(ds.coords))}.")
    init_time = utc_naive(init_time)
    if ds.init_time.size != 1 or utc_naive(ds.init_time.values.reshape(-1)[0]) != init_time:
        raise ValueError("Store init_time does not match the requested initialization.")
    if not np.issubdtype(ds.time.dtype, np.timedelta64):
        raise ValueError("WN2 time must decode to forecast-lead timedeltas; refusing ambiguous time units.")
    if not (0 < lead_hours <= 360 and lead_hours % 6 == 0):
        raise ValueError("Expected a six-hour lead within the 15-day forecast horizon.")
    lead = pd.Timedelta(hours=lead_hours)
    if member is not None and member not in ds.sample.values:
        raise ValueError(f"Member label {member!r} is not available in this run.")
    if np.timedelta64(lead.value, "ns") not in ds.time.values:
        raise ValueError(f"Exact {lead_hours}-hour lead is unavailable; no nearest forecast was substituted.")
    missing = set(variables) - set(ds.data_vars)
    if missing:
        raise ValueError(f"Requested fields unavailable: {sorted(missing)}.")
    snap = ds[list(variables)].sel(time=lead)
    if member is not None:
        snap = snap.sel(sample=member)
    target = init_time + lead
    if "datetime" in snap.coords and (snap.datetime.size != 1 or utc_naive(snap.datetime.values.reshape(-1)[0]) != target):
        raise ValueError("WN2 datetime is inconsistent with initialization + lead.")
    if level is not None:
        if "level" not in snap.dims or level not in snap.level.values:
            raise ValueError(f"Pressure level {level} hPa is unavailable.")
        if level_stencil is not None:
            if len(level_stencil) != 3 or len(set(level_stencil)) != 3 or level not in level_stencil:
                raise ValueError("PV needs three distinct pressure levels including the target.")
            if not set(level_stencil).issubset(set(snap.level.values)):
                raise ValueError("Requested PV pressure stencil is unavailable.")
            snap = snap.sel(level=list(level_stencil)).sortby("level")
        else:
            snap = snap.sel(level=level)
    elif "level" in snap.dims:
        raise ValueError("Surface preset unexpectedly retains a pressure-level dimension.")
    west, east, south, north = domain
    if not (-180 <= west < east <= 360 and -90 <= south < north <= 90):
        raise ValueError("Invalid geographic domain.")
    # The atlas domains are in East Asia, valid in both common longitude conventions.
    for coordinate, lo, hi in (("lat", south, north), ("lon", west, east)):
        values = np.asarray(snap[coordinate].values)
        if values.ndim != 1 or len(values) < 2:
            raise ValueError(f"Expected a one-dimensional {coordinate} grid.")
        snap = snap.sel({coordinate: slice(lo, hi) if values[0] < values[-1] else slice(hi, lo)})
        if snap.sizes[coordinate] < 2:
            raise ValueError(f"Requested region has too few {coordinate} cells.")
        actual = snap[coordinate].values
        if float(np.min(actual)) > lo + .26 or float(np.max(actual)) < hi - .26:
            raise ValueError(f"Forecast grid does not cover requested {coordinate} bounds.")
    sample_dims = ("sample",) if member is None else ()
    pressure_dims = ("level",) if level_stencil is not None else ()
    order = sample_dims + pressure_dims + ("lat", "lon")
    for name in variables:
        if set(snap[name].dims) != set(order):
            raise ValueError(f"Unexpected remaining dimensions for {name}: {snap[name].dims}.")
    return snap.transpose(*order).sortby("lat").sortby("lon")


def pv_pressure_stencil(available_levels, target):
    levels = sorted({int(p) for p in available_levels})
    if target not in levels or len(levels) < 3:
        raise ValueError("Ertel PV requires the target and at least three available pressure levels.")
    index = levels.index(target)
    first = max(0, min(index - 1, len(levels) - 3))
    stencil = levels[first:first + 3]
    method = "centered" if stencil[0] < target < stencil[-1] else "one-sided at pressure-range boundary"
    return stencil, method


def diagnostic_settings(ds, spec, domain):
    if spec.key not in DERIVED_FIELDS:
        return None
    settings = {"algorithm_version": 2, "numerical_precision": "float64", "earth_radius_m": EARTH_RADIUS_M,
                "horizontal_derivative": "second-order differences on spherical latitude/longitude grid",
                "halo_cells": 2, "below_ground_mask": "not applied; source surface pressure/terrain unavailable",
                "temporal_operation": "instantaneous forecast snapshot"}
    if spec.key == "ertel_pv":
        stencil, method = pv_pressure_stencil(ds.level.values if ds is not None else WN2_PRESSURE_LEVELS, spec.level)
        settings.update(pressure_stencil_hpa=stencil, vertical_derivative=method,
                        pressure_derivative_units="Pa", theta_reference_hpa=1000,
                        theta_kappa=KAPPA, earth_omega_s1=EARTH_OMEGA_S1,
                        gravity_ms2=STANDARD_GRAVITY, pv_definition="dry hydrostatic pressure-coordinate Ertel PV",
                        formula="-g * (du_dp*dtheta_dy - dv_dp*dtheta_dx + (zeta+f)*dtheta_dp)",
                        display_multiplier=1e6)
    else:
        settings.update(formula="[du/dlambda + d(v*cos(phi))/dphi] / [R*cos(phi)]", display_multiplier=1e5)
    return settings


def diagnostic_domain(ds, domain):
    """Include two source cells outside map bounds when available, then crop after differentiation."""
    lat, lon = ds.lat.values, ds.lon.values
    dlat, dlon = abs(float(lat[1] - lat[0])), abs(float(lon[1] - lon[0]))
    west, east, south, north = domain
    return (max(west - 2 * dlon, float(np.min(lon))), min(east + 2 * dlon, float(np.max(lon))),
            max(south - 2 * dlat, float(np.min(lat))), min(north + 2 * dlat, float(np.max(lat))))


def compact_source_load(dataset):
    """Decode one selected variable, copy its small arrays, and release its source buffer."""
    import zarr
    from numcodecs import blosc
    blosc.set_nthreads(1)
    selected = dataset.copy(deep=False)
    with zarr.config.set({'async.concurrency': 1, 'threading.max_workers': 1}):
        for name in list(selected.data_vars):
            loaded = selected[name].load(scheduler='synchronous')
            selected[name] = xr.DataArray(np.array(loaded.values, copy=True, order='C'),
                dims=loaded.dims, coords={d:np.array(loaded[d].values, copy=True) for d in loaded.dims},
                attrs=dict(loaded.attrs))
            del loaded
            gc.collect()
    return selected


def derive_field(snap, spec, domain):
    """Dry hydrostatic PV and signed horizontal divergence with spherical metric terms.

    u/v are eastward/northward winds. Pressure is in Pa; theta references 1000 hPa.
    PV includes both vertical-shear/horizontal-theta terms, not just (zeta+f)*dtheta/dp.
    """
    for name in spec.variables:
        expected = {"kelvin"} if name == "temperature" else {"wind"}
        if unit_kind(snap[name].attrs.get("units", "")) not in expected:
            raise ValueError(f"Unexpected units for derived-field input {name}: {snap[name].attrs.get('units')!r}.")
    # Only regional inputs are retained; original packed source chunks are decoded serially.
    snap = compact_source_load(snap)
    phi = np.deg2rad(np.asarray(snap.lat.values, dtype=float))
    lam = np.deg2rad(np.asarray(snap.lon.values, dtype=float))
    if len(phi) < 3 or len(lam) < 3 or np.any(np.abs(np.cos(phi)) < 1e-6):
        raise ValueError("Diagnostics need at least three latitudes/longitudes away from the poles.")
    if np.any(np.diff(phi) <= 0) or np.any(np.diff(lam) <= 0):
        raise ValueError("Diagnostic latitude/longitude must increase; select_forecast normalizes ordering.")
    cosphi = np.cos(phi)[:, None]
    u = np.asarray(snap.u_component_of_wind.values, dtype=float)
    v = np.asarray(snap.v_component_of_wind.values, dtype=float)
    if spec.key == "divergence":
        values = (np.gradient(u, lam, axis=-1, edge_order=2)
                  + np.gradient(v * cosphi, phi, axis=-2, edge_order=2)) / (EARTH_RADIUS_M * cosphi) * 1e5
        dims = snap.u_component_of_wind.dims
    elif spec.key == "ertel_pv":
        pressure = snap.level.values.astype(float) * 100.0
        if len(pressure) != 3 or np.any(np.diff(pressure) <= 0):
            raise ValueError("PV needs three distinct, increasing pressure levels.")
        vertical_axis = snap.temperature.get_axis_num('level')
        if snap.temperature.dims != snap.u_component_of_wind.dims or snap.temperature.dims != snap.v_component_of_wind.dims:
            raise ValueError('PV temperature and wind dimensions must match.')
        pressure_shape = [1] * snap.temperature.ndim
        pressure_shape[vertical_axis] = len(pressure)
        theta = np.asarray(snap.temperature.values, dtype=float) * (100000.0 / pressure.reshape(pressure_shape)) ** KAPPA
        theta_p = np.gradient(theta, pressure, axis=vertical_axis, edge_order=2)
        u_p = np.gradient(u, pressure, axis=vertical_axis, edge_order=2)
        v_p = np.gradient(v, pressure, axis=vertical_axis, edge_order=2)
        theta_x = np.gradient(theta, lam, axis=-1, edge_order=2) / (EARTH_RADIUS_M * cosphi)
        theta_y = np.gradient(theta, phi, axis=-2, edge_order=2) / EARTH_RADIUS_M
        zeta = (np.gradient(v, lam, axis=-1, edge_order=2)
                - np.gradient(u * cosphi, phi, axis=-2, edge_order=2)) / (EARTH_RADIUS_M * cosphi)
        coriolis = 2 * EARTH_OMEGA_S1 * np.sin(phi)[:, None]
        pv = -STANDARD_GRAVITY * (u_p * theta_y - v_p * theta_x + (zeta + coriolis) * theta_p)
        index = list(snap.level.values).index(spec.level)
        values = np.take(pv, index, axis=vertical_axis) * 1e6
        dims = tuple(dim for dim in snap.temperature.dims if dim != 'level')
    else:
        raise ValueError(f"Unknown derived diagnostic {spec.key}.")
    result = xr.Dataset({"value": (dims, values)}, coords={dim: snap[dim] for dim in dims})
    west, east, south, north = domain
    result = result.sel(lat=slice(south, north), lon=slice(west, east)).reset_coords(drop=True)
    result.value.attrs = {"units": spec.units, "long_name": spec.title}
    return result


def unit_kind(units):
    value = str(units).lower().strip().replace(" ", "").replace("**", "^")
    value = value.replace("²", "2").replace("⁻¹", "-1").replace("⁻²", "-2").replace("^", "")
    value = value.replace("(", "").replace(")", "").replace("·", "")
    groups = {
        "geopotential": {"m2/s2", "m2s-2"}, "height": {"m", "gpm", "geopotentialmetres", "geopotentialmeters"},
        "wind": {"m/s", "ms-1"}, "kelvin": {"k", "kelvin"}, "celsius": {"degc", "celsius", "°c"},
        "humidity": {"kg/kg", "kgkg-1", "1"}, "pa": {"pa"}, "hpa": {"hpa", "mbar", "mb"},
        "vertical_velocity": {"pa/s", "pas-1"}, "millimeters": {"mm"},
    }
    return next((kind for kind, choices in groups.items() if value in choices), None)


def convert_field(snap, spec):
    def field(name, accepted):
        result = snap[name]
        kind = unit_kind(result.attrs.get("units", ""))
        if kind not in accepted:
            raise ValueError(f"Unexpected/missing units for {name}: {result.attrs.get('units')!r}. Check schema before converting.")
        return result, kind

    if spec.conversion == "wind":
        u, _ = field(spec.variables[0], {"wind"})
        v, _ = field(spec.variables[1], {"wind"})
        result = xr.Dataset({"value": np.hypot(u, v), "u": u, "v": v})
    else:
        accepted = {"height": {"geopotential", "height"}, "temperature": {"kelvin", "celsius"},
                    "humidity": {"humidity"}, "pressure": {"pa", "hpa"},
                    "precipitation": {"height", "millimeters"}, "identity": {"vertical_velocity"},
                    "wind_component": {"wind"}, "geopotential": {"geopotential"}}
        value, kind = field(spec.variables[0], accepted[spec.conversion])
        if spec.conversion == "height" and kind == "geopotential":
            value = value / 9.80665
        elif spec.conversion == "temperature" and kind == "kelvin":
            value = value - 273.15
        elif spec.conversion == "humidity":
            value = value * 1000
        elif spec.conversion == "pressure" and kind == "pa":
            value = value / 100
        elif spec.conversion == "precipitation" and kind == "height":
            value = value * 1000
        result = xr.Dataset({"value": value})
    # Cache only spatial fields, not scalar time/level coordinates that differ per row.
    result = result.reset_coords(drop=True)
    result["value"].attrs = {"units": spec.units, "long_name": spec.title}
    if "u" in result:
        result.u.attrs = result.v.attrs = {"units": "m s-1"}
    return result


def cache_identity(store, init_time, lead, member, spec, domain, diagnostic=None):
    identity = {"schema": SCHEMA_VERSION, "store": store, "init_time": iso_utc(init_time),
            "lead_hours": int(lead), "member": str(member), "field": spec.key,
            "variables": list(spec.variables), "level_hpa": spec.level,
            "conversion": spec.conversion, "domain": list(domain)}
    if diagnostic is not None:
        identity["diagnostic"] = diagnostic
    return identity


def forecast_input_group(archive, store, ds, request, spec, domain, start, end, *, level_stencil=None):
    """Shared regional source-variable cache; compatible 36/37 reads reuse u/v without decoding again."""
    selected = select_forecast(ds,request['init_time'],int(request['lead_hours']),None,
        spec.variables,spec.level,domain,level_stencil=level_stencil).isel(sample=slice(start,end))
    root=getattr(archive,'input_cache_dir',None)
    if root is None:return compact_source_load(selected)
    pieces=[]
    for name in spec.variables:
        identity=dict(version=1,store=store,init_time=iso_utc(request['init_time']),lead_hours=int(request['lead_hours']),
            members=[str(x) for x in selected.sample.values.tolist()],variable=name,
            member_coordinate_dtype=str(selected.sample.dtype),
            level_hpa=spec.level,level_stencil=level_stencil,domain=list(domain))
        encoded=json.dumps(identity,sort_keys=True)
        path=Path(root)/('input_'+hashlib.sha256(encoded.encode()).hexdigest()[:24]+'.nc')
        if path.is_file():
            with xr.open_dataset(path) as saved:
                if saved.attrs.get('identity')!=encoded:raise ValueError('Regional input cache identity mismatch.')
                piece=saved.load()
        else:
            piece=compact_source_load(selected[[name]]).reset_coords(drop=True)
            # Do not freeze an unfinished archive chunk into a persistent cache.
            if np.isfinite(piece[name].values).all():
                path.parent.mkdir(parents=True,exist_ok=True);piece.attrs={'identity':encoded}
                temporary=path.with_suffix('.tmp.nc');piece.to_netcdf(temporary);temporary.replace(path)
        pieces.append(piece)
    # combine_attrs='drop' also drops DATA-VARIABLE attrs, including the wind units
    # required by the derivative/unit checks. Drop only dataset-level cache identity;
    # the u/v pieces intentionally have different identities.
    merged=xr.merge(pieces,combine_attrs='drop')
    for piece in pieces:
        for name in piece.data_vars:
            merged[name].attrs=dict(piece[name].attrs)
    return merged


def load_panel(archive, cache_dir, request, member, spec, domain):
    store, ds = archive.run(request["init_time"])
    diagnostic = diagnostic_settings(ds, spec, domain)
    identity = cache_identity(store, request["init_time"], request["lead_hours"], member, spec, domain, diagnostic)
    encoded = json.dumps(identity, sort_keys=True)
    digest = hashlib.sha256(encoded.encode()).hexdigest()[:24]
    path = Path(cache_dir) / f"wn2_{digest}.nc"
    if path.exists():
        with xr.open_dataset(path) as cached:
            if cached.attrs.get("identity") != encoded:
                raise ValueError(f"Cache identity mismatch: {path}.")
            result = cached.load()
        hit = True
    else:
        selection_domain = diagnostic_domain(ds, domain) if diagnostic else domain
        stencil = diagnostic.get("pressure_stencil_hpa") if diagnostic else None
        if getattr(archive,'input_cache_dir',None) is not None:
            labels=ds.sample.values.tolist();position=labels.index(member)
            start=(position//4)*4;end=min(start+4,len(labels))
            selection_domain=diagnostic_domain(ds,domain)
            snap=forecast_input_group(archive,store,ds,request,spec,selection_domain,start,end,level_stencil=stencil).sel(sample=member)
        else:
            snap = select_forecast(ds, request["init_time"], int(request["lead_hours"]), member,
                                   spec.variables, spec.level, selection_domain, level_stencil=stencil)
        # Historical chunks include 4 members and all 13 levels over the globe.
        # Decode chunks serially to limit RAM; only the selected regional slice is retained.
        result = derive_field(snap, spec, domain) if diagnostic else convert_field(compact_source_load(snap), spec)
        if not diagnostic:
            result=result.sel(lat=slice(domain[2],domain[3]),lon=slice(domain[0],domain[1]))
        if not np.isfinite(result.value.values).any():
            raise ValueError("Selected forecast field has no finite data in this region.")
        result.attrs["identity"] = encoded
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.nc")
        result.to_netcdf(temporary)
        temporary.replace(path)
        hit = False
    record = {**identity, "event_number": int(request["event_number"]), "review_key": request["review_key"],
              "event_start": iso_utc(request["event_start"]), "event_end": iso_utc(request["event_end"]),
              "event_peak": iso_utc(request["event_peak"]), "valid_time": iso_utc(request["valid_time"]),
              "onset_offset_hours": float(request["onset_offset_hours"]), "units": spec.units,
              "field_title": spec.title, "display_min": spec.limits[0], "display_max": spec.limits[1],
              "palette": spec.palette, "cache_hit": hit, "cache_file": str(path), "status": "complete",
              "source_layout": ds.attrs.get("source_layout", "documented_single_run_schema"),
              "source_variable_units": json.dumps({name: {"units": ds[name].attrs.get("units"),
                  "units_source": ds[name].attrs.get("units_source", "source variable attributes")} for name in spec.variables}, sort_keys=True),
              "plot_style_version": PLOT_STYLE_VERSION,
              "wind_vector_spacing_degrees": 1 if domain[1] - domain[0] <= 25 else 2,
              "wind_quiver_scale": 350, "wind_key_ms": 10,
              "height_contour_interval_m": (60 if spec.level is not None and spec.level <= 500 else 30) if spec.conversion == "height" else None,
              "training_cutoff_status": "operational archive training cutoff not verified"}
    return {"data": result, "metadata": record, "spec": spec, "domain": tuple(domain)}


def event_panels(archive, cache_dir, row, member, specs, domains, progress=print):
    if not specs or len(specs) != len(domains):
        raise ValueError("Choose one or more fields with a domain for each plot row.")
    requests = forecast_requests(row)
    panels = []
    for row_index, (spec, domain) in enumerate(zip(specs, domains)):
        for request in requests.to_dict("records"):
            request.update(event_number=int(row.event_number), review_key=row.review_key,
                           event_end=row.event_end, event_peak=row.event_peak)
            progress(f"Row {row_index + 1} | {spec.title} | {request['lead_days']}-day lead | member {member}")
            panel = load_panel(archive, cache_dir, request, member, spec, domain)
            panel["metadata"].update(vortex_label_metadata(row))
            panel["metadata"]["row_index"] = row_index
            panels.append(panel)
    verify_six_panels(panels)
    return panels


def verify_six_panels(panels):
    if not panels or len(panels) % 3:
        raise ValueError("A complete event needs three leads for each field row.")
    for key in ("member", "valid_time", "review_key"):
        if len({p["metadata"][key] for p in panels}) != 1:
            raise ValueError(f"Six-panel group mixes {key} values.")
    rows = sorted({p['metadata']['row_index'] for p in panels})
    if rows != list(range(len(panels)//3)):
        raise ValueError('Plot row indices are not consecutive.')
    for row in rows:
        group = [p for p in panels if p["metadata"]["row_index"] == row]
        if sorted(p["metadata"]["lead_hours"] for p in group) != list(LEAD_HOURS):
            raise ValueError("Each row must contain exactly the 1-, 5-, and 10-day leads.")
        if len({json.dumps([p["spec"].key, p["spec"].level, p["spec"].limits, p["domain"]]) for p in group}) != 1:
            raise ValueError("Plot settings differ within a row.")
    for panel in panels:
        m = panel["metadata"]
        if utc_naive(m["init_time"]) + pd.Timedelta(hours=m["lead_hours"]) != utc_naive(m["valid_time"]):
            raise ValueError("Initialization + forecast lead does not equal valid time.")


def prepare_map_assets():
    """Resolve Natural Earth files once, before drawing, so network errors are clear."""
    import cartopy.io.shapereader as shpreader
    for category, name in (("physical", "coastline"), ("cultural", "admin_0_boundary_lines_land")):
        shpreader.natural_earth(resolution="110m", category=category, name=name)


def draw_panel(ax, panel, features=True):
    from matplotlib.colors import TwoSlopeNorm
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    spec, ds, metadata = panel["spec"], panel["data"], panel["metadata"]
    crs = ccrs.PlateCarree()
    ax.set_extent(panel["domain"], crs=crs)
    low, high = spec.limits
    if spec.key in DERIVED_FIELDS:
        if not low < 0 < high:
            raise ValueError("Divergence/PV color scales must include negative values, zero, and positive values.")
        levels = np.r_[np.linspace(low, 0, 7), np.linspace(0, high, 7)[1:]]
        norm = TwoSlopeNorm(vmin=low, vcenter=0, vmax=high)
    else:
        levels, norm = np.linspace(low, high, 13), None
    shade = ax.contourf(ds.lon.values, ds.lat.values, ds.value.values, levels=levels,
                        cmap=spec.palette, norm=norm, extend="both", transform=crs)
    if spec.conversion == "height":
        interval = 60 if spec.level is not None and spec.level <= 500 else 30
        lo, hi = float(ds.value.min()), float(ds.value.max())
        contours = np.arange(np.floor(lo / interval) * interval, hi + interval, interval)
        if len(contours) > 1 and hi > lo:
            cs = ax.contour(ds.lon.values, ds.lat.values, ds.value.values,
                            levels=contours, colors="0.2", linewidths=.6, transform=crs)
            ax.clabel(cs, fontsize=7, fmt="%.0f", inline=True)
    if "u" in ds:
        # Regional winds get 1° vectors; the larger circulation map gets 2°.
        spacing = metadata["wind_vector_spacing_degrees"]
        lat_step = max(1, int(round(spacing / abs(float(ds.lat[1] - ds.lat[0])))))
        lon_step = max(1, int(round(spacing / abs(float(ds.lon[1] - ds.lon[0])))))
        sub = ds.isel(lat=slice(None, None, lat_step), lon=slice(None, None, lon_step))
        arrows = ax.quiver(sub.lon.values, sub.lat.values, sub.u.values, sub.v.values,
                           transform=crs, angles="uv", scale=metadata["wind_quiver_scale"], width=.003)
        ax.quiverkey(arrows, .82, -.10, metadata["wind_key_ms"], "10 m s⁻¹", labelpos="E", coordinates="axes", fontproperties={"size": 8})
    if features:
        ax.coastlines(resolution="110m", linewidth=.7)
        ax.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=.4, edgecolor=".4")
    for name, vertices in POLYGONS.items():
        xy = np.asarray(vertices + [vertices[0]])
        ax.plot(xy[:, 0], xy[:, 1], color="darkmagenta" if name == "JPCZ polygon" else "darkorange",
                linewidth=1.2, transform=crs, label=name)
    grid = ax.gridlines(draw_labels=True, linewidth=.35, color=".4", alpha=.5)
    grid.top_labels = grid.right_labels = False
    grid.xlabel_style = grid.ylabel_style = {"size": 8}
    member_title = (f"mean of {metadata['ensemble_size']} members" if metadata.get('ensemble_statistic')=='mean'
                    else f"member {metadata['member']}")
    title = (f"Observed event: {vortex_plot_label(metadata)}\n"
                 f"{spec.title} | {member_title} | {metadata['lead_hours'] // 24}-day lead\n"
                 f"Init: {utc_naive(metadata['init_time']):%Y-%m-%d %H:%M} UTC\n"
                 f"Valid: {utc_naive(metadata['valid_time']):%Y-%m-%d %H:%M} UTC")
    if spec.key == "ertel_pv":
        method = metadata["diagnostic"]["vertical_derivative"]
        stencil = "/".join(map(str, metadata["diagnostic"]["pressure_stencil_hpa"]))
        title += f"\nPV stencil {stencil} hPa · {'one-sided' if method.startswith('one-sided') else 'centered'}"
    ax.set_title(title, fontsize=9, pad=9)
    return shade


def colorbar_label(spec):
    return "10⁻⁵ s⁻¹\nblue: convergence; red: divergence" if spec.key == "divergence" else spec.units


def render_event(panels, row, features=True):
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    verify_six_panels(panels)
    rows = len(panels)//3
    fig, axes = plt.subplots(rows, 3, figsize=(17, 3.9*rows+3), squeeze=False,
                             subplot_kw={"projection": ccrs.PlateCarree()})
    fig.subplots_adjust(left=.045, right=.91, top=.80, bottom=.12, hspace=.52, wspace=.22)
    for index, panel in enumerate(panels):
        artist = draw_panel(axes.flat[index], panel, features)
        if index % 3 == 2:
            position = axes.flat[index].get_position()
            cax = fig.add_axes([.935, position.y0, .012, position.height])
            fig.colorbar(artist, cax=cax, label=colorbar_label(panel["spec"]))
    m = panels[0]["metadata"]
    peak = pd.to_numeric(row.get("event_peak_D_1e5_s-1", np.nan), errors="coerce")
    peak = float(peak) if pd.notna(peak) else float('nan')
    fig.suptitle(f"WeatherNext 2 | JPCZ event {int(row.event_number)} | Observed event: {vortex_plot_label(row)} | ensemble member {m['member']}\n"
                 f"Catalog start: {utc_naive(row.event_start):%Y-%m-%d %H:%M} UTC  |  "
                 f"end: {utc_naive(row.event_end):%Y-%m-%d %H:%M} UTC\n"
                 f"Target: {utc_naive(m['valid_time']):%Y-%m-%d %H:%M} UTC  "
                 f"(target − onset: {m['onset_offset_hours']:+g} h)  |  "
                 f"Peak: {utc_naive(row.event_peak):%Y-%m-%d %H:%M} UTC; D12 = {peak:.2f} × 10⁻⁵ s⁻¹",
                 fontsize=12, y=.985, linespacing=1.6)
    axes[0, 0].legend(loc="lower left", fontsize=7, framealpha=.85)
    fig.text(.05, .045, "1 / 5 / 10 days = exact forecast leads to the same target valid time. "
             "Magenta: JPCZ polygon; orange: coastal wedge.\n"
             "Study window is provisional: operational WN2 training cutoff unverified. "
             "Pressure-level fields/diagnostics are unmasked below the surface (especially 1000 hPa).\n"
             "Source: Google DeepMind / Google Research WeatherNext 2 experimental historical data (CC BY 4.0).",
             fontsize=8, linespacing=1.7)
    return fig


def export_event(panels, row, output_dir, figure=None, features=True):
    """Six standalone panels plus the overview, metadata, settings, and attribution."""
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    verify_six_panels(panels)
    metadata = [p["metadata"] for p in panels]
    # Include plotting settings and event identity; cache-hit status is irrelevant.
    stable = [{k: v for k, v in m.items() if k not in ("cache_hit", "cache_file")} for m in metadata]
    signature = hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()[:12]
    m = metadata[0]
    safe_member = re.sub(r"[^A-Za-z0-9_.-]", "_", m["member"])
    destination = Path(output_dir) / (f"event_{int(row.event_number):04d}_start{utc_naive(row.event_start):%Y%m%dT%H%M}"
                                    f"_member{safe_member}_{signature}")
    destination.mkdir(parents=True, exist_ok=True)
    required = [destination / f"overview.{ext}" for ext in ("png", "pdf")]
    for panel in panels:
        item = panel["metadata"]
        stem = f"row{item['row_index'] + 1}_{panel['spec'].key}_lead{item['lead_hours']:03d}h"
        required.extend(destination / f"{stem}.{ext}" for ext in ("png", "pdf"))
    required.extend(destination / name for name in ("forecast_metadata.csv", "settings.json", "attribution.txt"))
    marker = destination / "complete.json"
    if marker.exists() and all(path.exists() and path.stat().st_size > 0 for path in required):
        saved = json.loads(marker.read_text())
        if saved.get("signature") == signature:
            return destination
    marker.unlink(missing_ok=True)
    own_figure = figure is None
    figure = render_event(panels, row, features) if own_figure else figure
    for extension in ("png", "pdf"):
        figure.savefig(destination / f"overview.{extension}", dpi=180, bbox_inches="tight")
    if own_figure:
        plt.close(figure)
    for panel in panels:
        item = panel["metadata"]
        fig, ax = plt.subplots(figsize=(8, 6.8), subplot_kw={"projection": ccrs.PlateCarree()})
        fig.subplots_adjust(bottom=.20, top=.80)
        artist = draw_panel(ax, panel, features)
        fig.colorbar(artist, ax=ax, shrink=.8, pad=.08, label=colorbar_label(panel["spec"]))
        fig.suptitle(f"JPCZ event {int(row.event_number)} | WN2 ensemble member {item['member']}\n"
                     f"Onset {utc_naive(row.event_start):%Y-%m-%d %H:%M} UTC; target − onset {item['onset_offset_hours']:+g} h", fontsize=11)
        fig.text(.08, .04, "Google DeepMind / Google Research WN2 historical data, CC BY 4.0.\n"
                 "Magenta: JPCZ polygon; orange: coastal wedge. Pressure-level fields/diagnostics are unmasked below the surface.\n"
                 "Operational model training cutoff unverified; see metadata and attribution.txt.", fontsize=7)
        stem = f"row{item['row_index'] + 1}_{panel['spec'].key}_lead{item['lead_hours']:03d}h"
        for extension in ("png", "pdf"):
            fig.savefig(destination / f"{stem}.{extension}", dpi=180, bbox_inches="tight")
        plt.close(fig)
    pd.DataFrame(metadata).to_csv(destination / "forecast_metadata.csv", index=False)
    (destination / "settings.json").write_text(json.dumps(stable, indent=2, ensure_ascii=False))
    (destination / "attribution.txt").write_text(
        "© 2025 DeepMind Technologies Limited's machine learning models used to create the experimental data made available at "
        "https://developers.google.com/earth-engine/datasets/catalog/projects_gcp-public-data-weathernext_assets_weathernext_2_0_0 "
        "under CC BY 4.0 licence terms. This data is intended for experimental modelling only and is not intended, validated, "
        "or approved for real world use.\n\nOperational WN2 model training cutoff has not been verified.\n")
    # A complete marker is written only after all seven figure pairs and metadata exist.
    (destination / "complete.json").write_text(json.dumps({"signature": signature, "forecast_panels": len(panels), "member": m["member"]}))
    return destination


def find_notebook35_references(review_dir, row):
    records = []
    for path in sorted(Path(review_dir).glob("*_metadata.csv")):
        try:
            saved = pd.read_csv(path)
            if not all(c in saved for c in DATE_COLUMNS):
                continue
            match = pd.Series(True, index=saved.index)
            for column in DATE_COLUMNS:
                match &= pd.to_datetime(saved[column], utc=True, errors="coerce").dt.tz_localize(None).eq(utc_naive(row[column]))
            image = path.with_name(path.name.removesuffix("_metadata.csv") + ".png")
            for item in saved.loc[match].to_dict("records"):
                current = vortex_plot_label(row)
                matches_label = item.get("label_scheme") == VORTEX_LABEL_SCHEME and item.get("label") == current
                records.append({**item, "current_vortex_classification": current, "reference_label_current": matches_label,
                                "metadata_file": str(path), "image_file": str(image) if image.exists() else ""})
        except (ValueError, OSError, pd.errors.ParserError):
            continue
    result = pd.DataFrame(records)
    return result.sort_values("reference_label_current", ascending=False, kind="stable") if len(result) else result



def saved_forecast_map_records(output_dir):
    """Read export metadata once per batch, including earlier three-lead exports."""
    records=[]
    for path in sorted(Path(output_dir).glob('event_*/forecast_metadata.csv')):
        try:
            for row in pd.read_csv(path,keep_default_na=False).to_dict('records'):
                stem=path.parent/f"row{int(row['row_index'])+1}_{row['field']}_lead{int(row['lead_hours']):03d}h"
                if all(stem.with_suffix('.'+ext).is_file() for ext in ('pdf','png')):
                    records.append({**row,'figure':str(stem.with_suffix('.pdf'))})
        except (OSError,ValueError,KeyError):continue
    return records


def find_saved_forecast_map(records,row,request,member,spec,domain):
    expected=dict(review_key=str(row.review_key),member=str(member),field=spec.key,level_hpa=spec.level,
        init_time=iso_utc(request['init_time']),valid_time=iso_utc(request['valid_time']),
        plot_style_version=PLOT_STYLE_VERSION,display_min=spec.limits[0],display_max=spec.limits[1],
        palette=spec.palette,units=spec.units,conversion=spec.conversion,**vortex_label_metadata(row))
    for item in records:
        numeric={'level_hpa','plot_style_version','display_min','display_max'}
        if any((pd.to_numeric(item.get(k),errors='coerce')!=v if k in numeric else str(item.get(k) if item.get(k) is not None else '')!=str(v if v is not None else '')) for k,v in expected.items()):continue
        try:
            saved_domain=item['domain']
            if isinstance(saved_domain,str):saved_domain=json.loads(saved_domain.replace('(','[').replace(')',']'))
            if tuple(saved_domain)!=tuple(domain):continue
            if spec.key in DERIVED_FIELDS:
                diagnostic=item.get('diagnostic')
                if isinstance(diagnostic,str):
                    try:diagnostic=json.loads(diagnostic)
                    except ValueError:diagnostic=__import__('ast').literal_eval(diagnostic)
                if diagnostic!=diagnostic_settings(None,spec,domain):continue
            if Path(item['figure']).is_file():return item['figure']
        except (ValueError,TypeError,KeyError):continue
    return None


def export_single_forecast_map(archive,cache_dir,row,request,member,spec,domain,output_dir,*,features=True):
    """One missing lead/field, checkpointed independently of every other map."""
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    request={**request,'event_number':int(row.event_number),'review_key':row.review_key,
             'event_end':row.event_end,'event_peak':row.event_peak}
    # Resolve a string UI member label to the native source coordinate.
    _,source=archive.run(request['init_time'])
    matches=[label for label in source.sample.values.tolist() if str(label)==str(member)]
    if len(matches)!=1:raise ValueError('Requested member is not a unique native sample label.')
    panel=load_panel(archive,cache_dir,request,matches[0],spec,domain)
    panel['metadata'].update(vortex_label_metadata(row));panel['metadata']['row_index']=0
    metadata=panel['metadata'];stable={k:v for k,v in metadata.items() if k not in ('cache_hit','cache_file')}
    signature=hashlib.sha256(json.dumps(stable,sort_keys=True).encode()).hexdigest()[:12]
    folder=Path(output_dir)/f"event_{int(row.event_number):04d}_lead{int(request['lead_hours']):03d}_{spec.key}_{signature}"
    folder.mkdir(parents=True,exist_ok=True)
    stem=folder/f"row1_{spec.key}_lead{int(request['lead_hours']):03d}h"
    fig,ax=plt.subplots(figsize=(8,6.8),subplot_kw={'projection':ccrs.PlateCarree()})
    fig.subplots_adjust(bottom=.20,top=.80)
    image=draw_panel(ax,panel,features)
    fig.colorbar(image,ax=ax,shrink=.8,pad=.08,label=colorbar_label(spec))
    fig.suptitle(f"JPCZ event {int(row.event_number)} | WN2 ensemble member {member}\nOnset {utc_naive(row.event_start):%Y-%m-%d %H:%M} UTC; target − onset {metadata['onset_offset_hours']:+g} h",fontsize=11)
    fig.text(.08,.04,'Google DeepMind / Google Research WN2 historical data, CC BY 4.0.\nMagenta: JPCZ polygon; orange: coastal wedge. Pressure-level fields are unmasked below the surface.\nOperational model training cutoff unverified; selected-member map, not an ensemble mean.',fontsize=7)
    for ext in ('pdf','png'):
        path=stem.with_suffix('.'+ext);temporary=path.with_name(path.stem+'.tmp'+path.suffix)
        fig.savefig(temporary,dpi=180,bbox_inches='tight');temporary.replace(path)
    plt.close(fig)
    pd.DataFrame([metadata]).to_csv(folder/'forecast_metadata.csv',index=False)
    (folder/'settings.json').write_text(json.dumps([stable],indent=2))
    (folder/'complete.json').write_text(json.dumps(dict(signature=signature,forecast_panels=1)))
    return dict(output_dir=str(folder),figure=str(stem.with_suffix('.pdf')))


def ensemble_mean_identity(row, request, spec, domain, overrides=None, *, archive_root=ARCHIVE_ROOT):
    """Mean-map identity excludes lead-set size, so day 6 cannot invalidate day 5."""
    return json.loads(json.dumps(dict(version=1, statistic='mean of all 64 native member fields',
        review_key=str(row.review_key), event_number=int(row.event_number), field=spec.key,
        level_hpa=spec.level, units=spec.units, variables=spec.variables, domain=domain,
        archive_root=archive_root, conversion=spec.conversion, limits=spec.limits,
        palette=spec.palette, plot_style_version=PLOT_STYLE_VERSION,
        init_time=iso_utc(request['init_time']), valid_time=iso_utc(request['valid_time']),
        lead_hours=int(request['lead_hours']), overrides=overrides or {},
        diagnostic=diagnostic_settings(None,spec,domain), **vortex_label_metadata(row)), sort_keys=True))


def ensemble_mean_folder(output_dir, identity):
    signature=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    return Path(output_dir)/f"event_{identity['event_number']:04d}_mean64_{identity['field']}_{identity['lead_hours']:03d}_{signature}"


def ensemble_mean_part(archive, row, request, spec, domain, output_dir, member_start, member_stop):
    """At most 16 members per process; checkpoint each four-member spatial sum."""
    identity=ensemble_mean_identity(row,request,spec,domain,archive.overrides,archive_root=archive.root)
    folder=ensemble_mean_folder(output_dir,identity);folder.mkdir(parents=True,exist_ok=True)
    store,source=archive.run(request['init_time']);labels=source.sample.values.tolist()
    if len(labels)!=64 or len(set(map(str,labels)))!=64:raise ValueError('Mean maps require all 64 distinct native members.')
    if not 0<=member_start<member_stop<=64 or member_start%4 or member_stop%4 or member_stop-member_start>16:
        raise ValueError('A mean-map worker handles at most four complete four-member groups.')
    stencil=pv_pressure_stencil(source.level.values,spec.level)[0] if spec.key=='ertel_pv' else None
    for start in range(member_start,member_stop,4):
        group_identity={**identity,'store':store,'members':[str(v) for v in labels[start:start+4]]}
        encoded=json.dumps(group_identity,sort_keys=True);path=folder/f'group_{start:02d}.nc'
        if path.is_file():
            try:
                with xr.open_dataset(path) as saved:
                    if (saved.attrs.get('identity')==encoded and saved.attrs.get('member_count')==4
                            and np.isfinite(saved.field_sum.values).all()
                            and np.isfinite(saved.field_sum_squares.values).all()):continue
            except (OSError,ValueError,KeyError):pass
        block=forecast_input_group(archive,store,source,request,spec,diagnostic_domain(source,domain),
                                   start,start+4,level_stencil=stencil)
        field=(derive_field(block,spec,domain) if spec.key in DERIVED_FIELDS else convert_field(block,spec)).value
        field=field.sel(lat=slice(domain[2],domain[3]),lon=slice(domain[0],domain[1]))
        if field.sizes.get('sample')!=4 or not np.isfinite(field.values).all():raise ValueError('Incomplete mean-map member group.')
        saved=xr.Dataset({'field_sum':field.sum('sample'), 'field_sum_squares':(field**2).sum('sample')},
                         attrs={'identity':encoded,'member_count':4})
        temporary=path.with_name('.'+path.name+'.tmp');saved.to_netcdf(temporary);temporary.replace(path)
        del saved,field,block;gc.collect()
    return {'folder':str(folder),'member_start':member_start,'member_stop':member_stop}


def export_ensemble_mean_map(row,request,spec,domain,output_dir,*,overrides=None,features=True,archive_root=ARCHIVE_ROOT):
    """Assemble 16 saved sums; no weather reader or 64-member array is needed."""
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    identity=ensemble_mean_identity(row,request,spec,domain,overrides,archive_root=archive_root)
    folder=ensemble_mean_folder(output_dir,identity);total=total2=None;members=[];store=None
    for start in range(0,64,4):
        with xr.open_dataset(folder/f'group_{start:02d}.nc') as saved:
            meta=json.loads(saved.attrs['identity'])
            if any(meta.get(k)!=v for k,v in identity.items()) or saved.attrs.get('member_count')!=4:
                raise ValueError('Mean-map group identity mismatch.')
            if store is not None and meta['store']!=store:raise ValueError('Mean-map groups use different forecast stores.')
            store=meta['store'];members.extend(meta['members'])
            a,b=saved.field_sum.load(),saved.field_sum_squares.load()
            if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite mean-map spatial sum.')
            if total is not None:
                if not total.lat.equals(a.lat) or not total.lon.equals(a.lon):raise ValueError('Mean-map grids differ.')
                total=total+a;total2=total2+b
            else:total,total2=a.copy(deep=True),b.copy(deep=True)
    if len(members)!=64 or len(set(members))!=64:raise ValueError('Mean-map membership is incomplete or duplicated.')
    mean=total/64;spread=np.sqrt(xr.where(total2/64-mean**2>0,total2/64-mean**2,0))
    if not np.isfinite(mean).all():raise ValueError('Nonfinite ensemble mean.')
    data=xr.Dataset({'value':mean,'ensemble_std':spread},attrs={'identity':json.dumps(identity,sort_keys=True),
        'member_count':64,'source_members':json.dumps(members),'store':store})
    path=folder/'ensemble_mean.nc';temporary=folder/'.ensemble_mean.tmp.nc';data.to_netcdf(temporary);temporary.replace(path)
    metadata={**identity,'member':'ensemble_mean_64','field_title':spec.title,'row_index':0,
        'ensemble_statistic':'mean','ensemble_size':64,'source_members':json.dumps(members),
        'event_start':iso_utc(row.event_start),'event_end':iso_utc(row.event_end),'event_peak':iso_utc(row.event_peak),
        'onset_offset_hours':float((utc_naive(request['valid_time'])-utc_naive(row.event_start))/pd.Timedelta(hours=1)),
        'palette':spec.palette,'display_min':spec.limits[0],'display_max':spec.limits[1],
        'conversion':spec.conversion,'plot_style_version':PLOT_STYLE_VERSION,'store':store}
    panel={'data':data,'metadata':metadata,'spec':spec,'domain':tuple(domain)}
    fig,ax=plt.subplots(figsize=(8,6.8),subplot_kw={'projection':ccrs.PlateCarree()});fig.subplots_adjust(bottom=.16,top=.83)
    artist=draw_panel(ax,panel,features);fig.colorbar(artist,ax=ax,shrink=.8,pad=.08,label=colorbar_label(spec))
    fig.suptitle(f"JPCZ event {int(row.event_number)} | WN2 mean of all 64 members",fontsize=12)
    fig.text(.07,.035,'Mean of member fields; ensemble spread retained in ensemble_mean.nc.\nGoogle DeepMind / Google Research, CC BY 4.0. Pressure-level fields are unmasked below the surface.',fontsize=7)
    stem=folder/f"row1_{spec.key}_lead{int(request['lead_hours']):03d}h"
    try:
        for extension in ('png','pdf'):
            target=stem.with_suffix('.'+extension);temporary=target.with_name('.'+target.stem+'.tmp'+target.suffix)
            fig.savefig(temporary,dpi=180,bbox_inches='tight');temporary.replace(target)
    finally:plt.close(fig)
    pd.DataFrame([metadata]).to_csv(folder/'forecast_metadata.csv',index=False)
    (folder/'settings.json').write_text(json.dumps([metadata],indent=2))
    marker=folder/'.complete.tmp.json'
    marker.write_text(json.dumps({'identity':identity,'forecast_panels':1,'ensemble_size':64,
        'grid_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}));marker.replace(folder/'complete.json')
    return {'output_dir':str(folder),'figure':str(stem.with_suffix('.pdf'))}


def export_catalog_ensemble_means(catalog,archive,output_dir,*,fields=None,lead_days=(1,3,5),job_runner,progress=print):
    """Review panels requested by Scott; source chunks shared with Notebook 37."""
    configurations=fields or [{'field':'divergence','level':925,'domain':(125.,145.,33.,47.)},
                              {'field':'height','level':500,'domain':(125.,145.,33.,47.)}]
    rows=[]
    for _,row in catalog.iterrows():
        for configuration in configurations:
            spec=replace(FIELD_PRESETS[configuration['field']],level=int(configuration['level']))
            domain=configuration['domain']
            for day in lead_days:
                request=forecast_requests(row,lead_hours=(int(day)*24,)).iloc[0].to_dict()
                identity=ensemble_mean_identity(row,request,spec,domain,archive.overrides,archive_root=archive.root)
                folder=ensemble_mean_folder(Path(output_dir)/'figures',identity)
                try:
                    marker=json.loads((folder/'complete.json').read_text())
                    cached=(marker.get('identity')==identity and marker.get('ensemble_size')==64 and
                            all((folder/f'row1_{spec.key}_lead{int(day)*24:03d}h.{ext}').is_file() for ext in ('png','pdf'))
                            and (folder/'ensemble_mean.nc').is_file()
                            and marker.get('grid_sha256')==hashlib.sha256((folder/'ensemble_mean.nc').read_bytes()).hexdigest())
                except (OSError,ValueError):cached=False
                payload={'row':row.to_dict(),'request':request,'spec':spec.__dict__,'domain':domain,'output_dir':str(Path(output_dir)/'figures')}
                try:
                    if not cached:
                        for start in range(0,64,16):
                            job_runner('atlas_mean_part',{**payload,'member_start':start,'member_stop':start+16})
                        job_runner('atlas_mean_export',payload)
                    status='saved'
                    detail='reused complete 64-member mean' if cached else 'exported mean of 64 member fields'
                except Exception as error:status,detail='failed',f'{type(error).__name__}: {error}'
                rows.append(dict(event_number=int(row.event_number),review_key=row.review_key,field=spec.key,
                                 pressure_hpa=spec.level,lead_days=day,status=status,detail=detail,output_dir=str(folder)))
                progress(f"WN2 ensemble mean | event {int(row.event_number)} | {spec.key} | {day} d: {status}")
                Path(output_dir).mkdir(parents=True,exist_ok=True)
                temporary=Path(output_dir)/'.ensemble_mean_status.tmp.csv';pd.DataFrame(rows).to_csv(temporary,index=False)
                temporary.replace(Path(output_dir)/'ensemble_mean_status.csv')
    return pd.DataFrame(rows)


def export_catalog_map_leads(catalog,archive,output_dir,*,member=0,fields=None,
                             lead_days=(1,3,5,7,8,9,10),job_runner=None,jobs_per_worker=1,progress=print):
    """Cache-first field/lead jobs; adding a field never invalidates completed fields."""
    fields=fields or [{'field':'divergence','level':925},{'field':'height','level':500}]
    if not lead_days or any(int(day)!=day or day<=0 or day>15 for day in lead_days):
        raise ValueError('Choose distinct integer forecast days in 1–15.')
    if len(set(lead_days))!=len(lead_days):raise ValueError('Duplicate forecast leads.')
    root=Path(output_dir);figures=root/'figures';figures.mkdir(parents=True,exist_ok=True)
    if jobs_per_worker not in (1,2,4):raise ValueError('Choose 1, 2 or 4 serial map jobs per bounded worker.')
    saved=saved_forecast_map_records(figures);records=[];pending=[]
    def checkpoint():
        temporary=root/'map_lead_progress.tmp.csv';pd.DataFrame(records).to_csv(temporary,index=False);temporary.replace(root/'map_lead_progress.csv')
    for _,row in catalog.iterrows():
        for config in fields:
            base=FIELD_PRESETS[config['field']];level=config.get('level',base.level)
            if base.key in ('height','geopotential') and level!=base.level and 'limits' not in config:
                raise ValueError('Specify height/geopotential limits away from 500 hPa.')
            spec=replace(base,level=level,limits=tuple(config.get('limits',base.limits)),palette=config.get('palette',base.palette))
            domain=tuple(config.get('domain',(125.,145.,33.,47.)))
            for request in forecast_requests(row,lead_hours=[24*int(day) for day in lead_days]).to_dict('records'):
                item=dict(event_number=int(row.event_number),review_key=row.review_key,field=spec.key,level_hpa=spec.level,
                    lead_days=request['lead_days'],member=str(member))
                try:
                    figure=find_saved_forecast_map(saved,row,request,member,spec,domain)
                    if figure:item.update(status='cached',figure=figure,error='')
                    else:
                        payload=dict(row=row.to_dict(),request=request,member=member,spec=spec.__dict__,domain=domain,
                            cache_dir=str(root/'regional_cache'),output_dir=str(figures))
                        if job_runner and jobs_per_worker>1:
                            item.update(status='pending',figure='',error='');pending.append((item,payload))
                        else:
                            result=job_runner('atlas_panel',payload) if job_runner else export_single_forecast_map(
                                archive,root/'regional_cache',row,request,member,spec,domain,figures)
                            item.update(status='complete',figure=result['figure'],error='')
                except Exception as error:item.update(status='failed',figure='',error=f'{type(error).__name__}: {error}')
                records.append(item)
                checkpoint()
                if item['status']!='pending':progress(f"Event {item['event_number']} | {spec.key} {spec.level} hPa | {request['lead_days']} d: {item['status']} {item['error']}")
    for start in range(0,len(pending),jobs_per_worker):
        group=pending[start:start+jobs_per_worker]
        try:
            replies=job_runner('atlas_panels',dict(jobs=[payload for _,payload in group]))['results']
            if len(replies)!=len(group):raise ValueError('Map worker returned an incomplete response.')
        except Exception as error:replies=[dict(error=f'{type(error).__name__}: {error}') for _ in group]
        for (item,_),reply in zip(group,replies):
            item.update(status='failed' if reply.get('error') else 'complete',figure=reply.get('figure',''),error=reply.get('error',''))
            checkpoint()
            progress(f"Event {item['event_number']} | {item['field']} {item['level_hpa']} hPa | {item['lead_days']} d: {item['status']} {item['error']}")
    return pd.DataFrame(records)


# --- Interactive browser ---

class WeatherNextBrowser:
    """One selected event × one selected member × two fields × three exact leads."""
    def __init__(self, catalog, archive, output_dir, review_dir, *, catalog_loader=None):
        import ipywidgets as widgets
        from IPython.display import display
        self.catalog = catalog.copy()
        self.catalog_loader = catalog_loader
        self.archive, self.output_dir, self.review_dir = archive, Path(output_dir), Path(review_dir)
        self.cache_dir = self.output_dir / "regional_cache"
        self.loaded = None
        self.schema = None
        self.access_error = ""
        self._updating = False
        self.search = widgets.Text(description="Find event:", placeholder="Event number, date, or review text", layout=widgets.Layout(width="650px"))
        self.event = widgets.Dropdown(description="Event:", layout=widgets.Layout(width="100%"))
        self.event_group = widgets.Dropdown(description='Category:', options=['All', 'Vortex', 'Non-vortex', 'Unknown'], value='All',
                                            layout=widgets.Layout(width='300px'))
        self.previous = widgets.Button(description="← Previous event", layout=widgets.Layout(width="190px"))
        self.next = widgets.Button(description="Next event →", layout=widgets.Layout(width="190px"))
        self.inspect = widgets.Button(description="Check data & members", button_style="info", layout=widgets.Layout(width="250px"))
        self.member = widgets.Dropdown(description="Member:", options=[], disabled=True)
        self.defaults = widgets.Button(description="Assignment defaults", layout=widgets.Layout(width="200px"))
        self.load = widgets.Button(description="Load six plots", button_style="primary", disabled=True)
        self.export = widgets.Button(description="Export six plots", button_style="success", disabled=True, layout=widgets.Layout(width="200px"))
        self.references = widgets.Button(description="Notebook 35 references", layout=widgets.Layout(width="250px"))
        self.refresh_labels = widgets.Button(description="Refresh vortex labels", layout=widgets.Layout(width="220px"))
        self.refresh_catalog = widgets.Button(description="Refresh catalog", disabled=catalog_loader is None,
                                              layout=widgets.Layout(width="180px"))
        self.details = widgets.HTML()
        self.field_help = widgets.HTML()
        self.state = widgets.HTML("Choose an event, then check WN2 access to read the actual member labels.")
        self.row_controls = []
        rows = []
        for index, key in enumerate(("height", "winds")):
            spec = FIELD_PRESETS[key]
            variable = widgets.Dropdown(description=f"Row {index+1}:", options=[(s.label, k) for k, s in FIELD_PRESETS.items()], value=key, layout=widgets.Layout(width="320px"))
            level = widgets.Dropdown(description="Level (hPa):", options=WN2_PRESSURE_LEVELS, value=spec.level,
                                     style={"description_width": "105px"}, layout=widgets.Layout(width="250px"))
            domain = widgets.Dropdown(description="Map:", options=list(DOMAINS), value=list(DOMAINS)[index], layout=widgets.Layout(width="420px"))
            low = widgets.FloatText(description="Scale min:", value=spec.limits[0], style={"description_width": "85px"}, layout=widgets.Layout(width="215px"))
            high = widgets.FloatText(description="Scale max:", value=spec.limits[1], style={"description_width": "85px"}, layout=widgets.Layout(width="215px"))
            controls = {"variable": variable, "level": level, "domain": domain, "low": low, "high": high}
            self.row_controls.append(controls)
            variable.observe(lambda change, i=index: self._variable_changed(i), names="value")
            for control in (level, domain, low, high):
                control.observe(self._changed, names="value")
            rows.append(widgets.VBox([widgets.HBox([variable, level]), widgets.HBox([domain, low, high])]))
        self.plot_output = widgets.Output()
        self.log_output = widgets.Output()
        self.reference_output = widgets.Output()
        self.search.observe(self._filter, names="value")
        self.event_group.observe(self._filter, names="value")
        self.event.observe(self._event_changed, names="value")
        self.member.observe(self._changed, names="value")
        self.previous.on_click(lambda _: self._move(-1))
        self.next.on_click(lambda _: self._move(1))
        self.inspect.on_click(self._inspect)
        self.defaults.on_click(self._defaults)
        self.load.on_click(self._load)
        self.export.on_click(self._export)
        self.references.on_click(self._references)
        self.refresh_labels.on_click(self._refresh_labels)
        self.refresh_catalog.on_click(self._refresh_catalog)
        self.view = widgets.VBox([
            widgets.HTML("<h3>WeatherNext 2 · JPCZ event browser</h3><p>One member · two variables · leads 1, 5, 10 days. "
                         "Controls do not download forecast fields until <b>Load six plots</b>. "
                         "Scale bounds stay fixed across leads/events until you change them.</p>"),
            widgets.HBox([self.refresh_catalog, self.refresh_labels, self.event_group]), self.search, self.event,
            widgets.HBox([self.previous, self.next, self.references]), self.details,
            widgets.HBox([self.inspect, self.member, self.defaults]), *rows, self.field_help,
            widgets.HBox([self.load, self.export]), self.state, self.log_output, self.plot_output, self.reference_output,
        ])
        self._filter()

    def selected_row(self):
        if self.event.value is None:
            raise ValueError("No matching event. Clear or change the search.")
        return self.catalog.loc[self.catalog.review_key.eq(self.event.value)].iloc[0].copy()

    def _filter(self, change=None):
        query = self.search.value.strip().lower()
        frame = self.catalog
        if self.event_group.value != 'All':
            groups = frame.apply(lambda row: vortex_classification(row), axis=1)
            groups = groups.where(groups.isin(['Vortex', 'Non-vortex']), 'Unknown')
            frame = frame.loc[groups.eq(self.event_group.value)]
        if query:
            text = frame.fillna("").astype(str).agg(" ".join, axis=1).str.lower()
            frame = frame.loc[text.str.contains(query, regex=False)]
        old = self.event.value
        self.event.options = [(f"Event {int(r.event_number)} | {r.event_start:%Y-%m-%d %H:%M} UTC | {r.event_duration_hours:g} h | "
                               + vortex_plot_label(r._asdict()), r.review_key) for r in frame.itertuples()]
        if old in [v for _, v in self.event.options]:
            self.event.value = old
        elif self.event.options:
            self.event.value = self.event.options[0][1]
        self._event_changed()

    def _move(self, step):
        values = [value for _, value in self.event.options]
        if self.event.value in values:
            self.event.value = values[min(max(values.index(self.event.value)+step, 0), len(values)-1)]

    def _event_changed(self, change=None):
        self._changed()
        self.reference_output.clear_output()
        if self.event.value is None:
            self.details.value = "<b>No matching events.</b>"
            self.load.disabled = self.inspect.disabled = True
            return
        self.inspect.disabled = False
        row = self.selected_row()
        requests = forecast_requests(row)
        peak = pd.to_numeric(row.get("event_peak_D_1e5_s-1", np.nan), errors="coerce")
        info = (f"<b>Event {int(row.event_number)} · {vortex_plot_label(row)}</b> · start {row.event_start:%Y-%m-%d %H:%M} UTC · "
                f"end {row.event_end:%Y-%m-%d %H:%M} UTC · duration {row.event_duration_hours:g} h<br>"
                f"Notebook 35 vortex screen: {vortex_classification(row)}<br>"
                f"Catalog peak {row.event_peak:%Y-%m-%d %H:%M} UTC · signed peak D12 {peak:.2f} × 10⁻⁵ s⁻¹ "
                "(negative = convergence; not precipitation intensity)<br>"
                f"<b>Forecast target {row.target_valid_time:%Y-%m-%d %H:%M} UTC</b> · target − onset {row.onset_offset_hours:+g} h · "
                "nearest six-hour time on the same UTC start date; ties earlier.<br>")
        for request in requests.itertuples():
            info += f"{request.lead_days}-day initialization: {request.init_time:%Y-%m-%d %H:%M} UTC &nbsp; "
        for key in ("case_label", "case_notes"):
            if pd.notna(row.get(key)):
                caption = "Legacy manual label (metadata only)" if key == "case_label" else "Case notes"
                info += f"<br>{caption}: {html.escape(str(row[key]))}"
        self.details.value = info
        self.load.disabled = self.member.value is None

    def _refresh_labels(self, _=None):
        self.catalog = refresh_vortex_labels(self.catalog, self.review_dir)
        self._filter()
        self.export.disabled = True
        self.state.value = "<b>Notebook 35 vortex labels refreshed.</b> Load six plots to apply the labels; matching forecast data are reused from cache."

    def _refresh_catalog(self, _=None):
        if self.catalog_loader is None:
            return
        try:
            fresh = self.catalog_loader()
            if fresh.empty:
                raise ValueError('No events in the configured study window.')
            self.archive.clear()
            self.catalog = fresh.copy()
            self.loaded, self.schema = None, None
            self.member.options = []
            self.member.disabled = True
            self.plot_output.clear_output()
            self._filter()
            self.state.value = f'<b>Catalog refreshed: {len(fresh)} events.</b> Check data &amp; members for a new event.'
        except Exception as error:
            self.state.value = '<b>Catalog refresh failed:</b> ' + html.escape(str(error))

    def _changed(self, change=None):
        if self._updating:
            return
        self.export.disabled = True
        self._update_field_help()
        if self.member.value is None:
            self.state.value = "<b>Member and plots locked until Check data &amp; members succeeds.</b>"
            if self.access_error:
                self.state.value += " Last check: " + html.escape(self.access_error)
            return
        self.state.value = ("<b>Selection changed.</b> Click Load six plots. Any figure below still shows its labeled, previously loaded selection."
                            if self.loaded else "Selections ready. Check WN2 access, then load six plots.")

    def _available(self, spec):
        return self.schema is None or set(spec.variables).issubset(self.schema.data_vars)

    def _variable_changed(self, index):
        controls = self.row_controls[index]
        spec = FIELD_PRESETS[controls["variable"].value]
        levels = list(map(int, self.schema.level.values)) if self.schema is not None and "level" in self.schema.coords else list(WN2_PRESSURE_LEVELS)
        controls["level"].disabled = spec.level is None
        controls["level"].options = levels if spec.level is not None else [None]
        controls["level"].value = (spec.level if spec.level in levels else levels[0]) if spec.level is not None else None
        controls["low"].value, controls["high"].value = spec.limits
        self._changed()

    def _update_field_help(self):
        messages = []
        for index, controls in enumerate(self.row_controls):
            key, level = controls["variable"].value, controls["level"].value
            if key == "divergence":
                messages.append(f"<b>Row {index+1} · derived divergence:</b> instantaneous spherical horizontal divergence "
                                "from this member's winds. <b>Negative/blue = convergence; positive/red = divergence.</b> "
                                "Units: 10⁻⁵ s⁻¹. This is not the catalog's 12-hour D12 measure.")
            elif key == "ertel_pv" and level is not None:
                levels = self.schema.level.values if self.schema is not None else WN2_PRESSURE_LEVELS
                try:
                    stencil, method = pv_pressure_stencil(levels, level)
                    messages.append(f"<b>Row {index+1} · derived dry Ertel PV at {level} hPa:</b> temperature and both wind "
                                    f"components at {' / '.join(map(str, stencil))} hPa; {method} vertical derivative. "
                                    "Includes vertical shear, horizontal potential-temperature gradients, relative vorticity, "
                                    "and Coriolis. Units: PVU. The 1000-hPa potential-temperature reference is distinct from the selected map level.")
                except ValueError as error:
                    messages.append(html.escape(str(error)))
                messages.append("<b>Low-level interpretation:</b> 1000 hPa can lie below the surface, including over sea "
                                "when surface pressure is lower. These fields lack a surface-pressure/terrain mask.")
        self.field_help.value = "<br>".join(messages)

    def _defaults(self, _=None):
        for index, key in enumerate(("height", "winds")):
            controls = self.row_controls[index]
            controls["variable"].value = key
            self._variable_changed(index)
            controls["domain"].value = list(DOMAINS)[index]
        self._changed()

    def _inspect(self, _=None):
        from IPython.display import display
        self.log_output.clear_output()
        self.inspect.disabled = self.load.disabled = self.export.disabled = True
        self.state.value = "<b>Checking WN2 forecast metadata…</b> Member and plots unlock after all three runs pass."
        with self.log_output:
            try:
                row = self.selected_row()
                details, schemas = [], []
                for request in forecast_requests(row).to_dict("records"):
                    print(f"Checking {request['lead_days']}-day initialization {iso_utc(request['init_time'])}…", flush=True)
                    store, ds = self.archive.run(request["init_time"])
                    # Also validates the assignment fields before any large field read.
                    member = self.member.value if self.member.value in ds.sample.values else ds.sample.values[0]
                    for key, domain in zip(("height", "winds"), DOMAINS.values()):
                        spec = FIELD_PRESETS[key]
                        snap = select_forecast(ds, request["init_time"], request["lead_hours"], member, spec.variables, spec.level, domain)
                        convert_field(snap, spec)  # unit checks; still lazy
                    details.append({"lead_days": request["lead_days"], "init_utc": iso_utc(request["init_time"]),
                                    "store": "gs://" + store, "members": ds.sizes["sample"], "schema": "verified"})
                    schemas.append(ds)
                labels = schemas[0].sample.values.tolist()
                # Do not hide member availability differences between runs.
                if any(labels != ds.sample.values.tolist() for ds in schemas[1:]):
                    raise ValueError("Member coordinate labels differ across the three runs; inspect before proceeding.")
                self.schema = schemas[0]
                self.access_error = ""
                old = self.member.value
                self.member.options = [(f"WN2 sample {label}", label) for label in labels]
                self.member.value = old if old in labels else (0 if 0 in labels else labels[0])
                self.member.disabled = False
                for i, controls in enumerate(self.row_controls):
                    common = set.intersection(*(set(ds.data_vars) for ds in schemas))
                    current = controls["variable"].value
                    controls["variable"].options = [(s.label, k) for k, s in FIELD_PRESETS.items() if set(s.variables).issubset(common)]
                    if current in [k for _, k in controls["variable"].options]:
                        controls["variable"].value = current
                    self._variable_changed(i)
                display(pd.DataFrame(details))
                self.output_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(details).assign(review_key=row.review_key).to_csv(
                    self.output_dir / f"access_check_event_{int(row.event_number):04d}.csv", index=False)
                display(self.schema)
                self.state.value = "<b>WN2 access and all three assignment runs checked.</b> Select one member, then Load six plots."
                self.load.disabled = False
            except Exception as error:
                self.access_error = f"{type(error).__name__}: {error}"
                self.state.value = "<b>Member and plots remain locked: the data check failed.</b> " + html.escape(self.access_error)
                print(f"{type(error).__name__}: {error}")
                print("For 401/403: rerun Google authentication with the approved account. For missing runs, check archive coverage or RUN_OVERRIDES.")
            finally:
                self.inspect.disabled = False

    def _settings(self):
        specs, domains = [], []
        for controls in self.row_controls:
            low, high = controls["low"].value, controls["high"].value
            if not np.isfinite([low, high]).all() or low >= high:
                raise ValueError("Each color scale needs finite minimum < maximum.")
            spec = replace(FIELD_PRESETS[controls["variable"].value], level=controls["level"].value, limits=(low, high))
            if spec.key in DERIVED_FIELDS and not low < 0 < high:
                raise ValueError("Divergence/PV scales must straddle zero so negative and positive values retain their colors.")
            specs.append(spec)
            domains.append(DOMAINS[controls["domain"].value])
        return specs, domains

    def _load(self, _=None):
        import matplotlib.pyplot as plt
        from IPython.display import display
        self.load.disabled = self.inspect.disabled = self.export.disabled = True
        self.state.value = "<b>Loading six plots for the selected event and member…</b> Derived fields are calculated from WN2 inputs."
        self.log_output.clear_output()
        with self.log_output:
            try:
                row = self.selected_row()
                specs, domains = self._settings()
                prepare_map_assets()
                panels = event_panels(self.archive, self.cache_dir, row, self.member.value, specs, domains)
                fig = render_event(panels, row)
                previous = self.loaded
                self.loaded = {"row": row, "panels": panels, "figure": fig}
                self.plot_output.clear_output(wait=True)
                with self.plot_output:
                    display(fig)
                plt.close(fig)  # widget retains the rendered figure; object remains exportable
                if previous:
                    plt.close(previous["figure"])
                self.export.disabled = False
                self.state.value = (f"<b>Displayed: event {int(row.event_number)}, member {html.escape(str(self.member.value))}, "
                                    "six verified forecast panels.</b> Export saves these exact displayed fields/settings.")
            except Exception as error:
                print(f"{type(error).__name__}: {error}")
                self.state.value = "<b>Six-panel load failed.</b> Any older figure retains its original labels. Completed regional subsets remain cached."
            finally:
                self.load.disabled = self.member.value is None or self.event.value is None
                self.inspect.disabled = self.event.value is None

    def _export(self, _=None):
        if self.loaded is None or self.export.disabled:
            return
        self.export.disabled = True
        with self.log_output:
            try:
                saved = export_event(self.loaded["panels"], self.loaded["row"], self.output_dir / "figures", self.loaded["figure"])
                print(f"Saved six individual plots + overview, PNG/PDF, metadata, and settings:\n{saved}")
            except Exception as error:
                print(f"Export failed: {type(error).__name__}: {error}")
            finally:
                self.export.disabled = False

    def _references(self, _=None):
        from IPython.display import Image, display
        self.reference_output.clear_output()
        with self.reference_output:
            try:
                refs = find_notebook35_references(self.review_dir, self.selected_row())
                if refs.empty:
                    print("No exported Notebook 35 figures with matching start/end/peak metadata were found. Open and export this event in Notebook 35 to add references.")
                    return
                print("Notebook 35 reference figures. Check displayed time/windows: these may be peak-centered. MODIS is daily daytime context, not event-hour matched.")
                if not refs.reference_label_current.all():
                    print("Some saved reference images have older titles. Current event label:", vortex_plot_label(self.selected_row()))
                    print("To change the text inside those PNG/PDF files, reopen the event in updated Notebook 35 and click Load maps to re-export it. A saved PNG cannot acquire new titles from a catalog refresh alone.")
                columns = [c for c in ("current_vortex_classification", "reference_label_current", "view_hour_utc", "window_start_utc", "window_end_exclusive_utc", "hours", "metadata_file", "image_file") if c in refs]
                display(refs[columns])
                # A comparison figure may contain multiple matched records; show it once.
                images = list(dict.fromkeys(p for p in refs.image_file if p))
                for path in images[:3]:
                    display(Image(filename=path, width=1100))
                if len(images) > 3:
                    print(f"Showing 3 of {len(images)} references; all paths are listed above.")
            except Exception as error:
                print(f"Reference lookup failed: {type(error).__name__}: {error}")

    def display(self):
        from IPython.display import display
        display(self.view)


def find_completed_forecast_export(output_dir, row, member, specs, domains, *, overrides=None):
    """Validate saved files/settings before any archive access or field calculation."""
    requests=forecast_requests(row).to_dict('records')
    label=vortex_label_metadata(row)
    for folder in sorted(Path(output_dir).glob(f'event_{int(row.event_number):04d}_*')):
        try:
            marker=json.loads((folder/'complete.json').read_text())
            records=json.loads((folder/'settings.json').read_text())
            digest=hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()[:12]
            if marker.get('signature')!=digest or len(records)!=len(specs)*3:continue
            required=[folder/'overview.png',folder/'overview.pdf',folder/'forecast_metadata.csv',folder/'attribution.txt']
            matches=True
            for index,(spec,domain) in enumerate(zip(specs,domains)):
                group=[item for item in records if item['row_index']==index]
                if len(group)!=3:matches=False;break
                for request in requests:
                    saved=next((item for item in group if item['lead_hours']==request['lead_hours']),{})
                    expected=dict(review_key=str(row.review_key),member=str(member),field=spec.key,
                        level_hpa=spec.level,variables=list(spec.variables),conversion=spec.conversion,
                        units=spec.units,field_title=spec.title,
                        domain=list(domain),display_min=spec.limits[0],display_max=spec.limits[1],
                        palette=spec.palette,init_time=iso_utc(request['init_time']),valid_time=iso_utc(request['valid_time']),
                        event_start=iso_utc(row.event_start),event_end=iso_utc(row.event_end),event_peak=iso_utc(row.event_peak),
                        plot_style_version=PLOT_STYLE_VERSION,**label)
                    if overrides and iso_utc(request['init_time']) in overrides:
                        expected['store']=str(overrides[iso_utc(request['init_time'])]).removeprefix('gs://').rstrip('/')
                    if spec.key=='divergence':expected['diagnostic']=diagnostic_settings(None,spec,domain)
                    if any(saved.get(key)!=value for key,value in expected.items()):matches=False;break
                    stem=f"row{index+1}_{spec.key}_lead{int(request['lead_hours']):03d}h"
                    required.extend(folder/f'{stem}.{extension}' for extension in ('png','pdf'))
            if matches and all(path.is_file() and path.stat().st_size for path in required):return folder
        except (OSError,ValueError,KeyError,TypeError,StopIteration):continue
    return None


def export_catalog_single_member(browser, limit=None, *, fields=None, job_runner=None, event_group='All'):
    """Optional explicit batch, using the last successful pilot's member/settings."""
    if browser.loaded is None:
        raise RuntimeError("First load and inspect one complete six-panel event in the browser.")
    pilot = browser.loaded["panels"]
    verify_six_panels(pilot)
    member_text = pilot[0]["metadata"]["member"]
    # Preserve the native coordinate type rather than casting a string to an index.
    labels = browser.schema.sample.values.tolist()
    matches = [value for value in labels if str(value) == member_text]
    if len(matches) != 1:
        raise ValueError("Pilot member cannot be resolved unambiguously from WN2 sample labels.")
    member = matches[0]
    specs, domains = [pilot[i]["spec"] for i in (0, 3)], [pilot[i]["domain"] for i in (0, 3)]
    if fields is not None:
        if not fields:raise ValueError('Select at least one batch field.')
        specs=[]
        for item in fields:
            base=FIELD_PRESETS[item['field']];level=item.get('level',base.level)
            if base.key in ('height','geopotential') and level!=base.level and 'limits' not in item:
                raise ValueError('Choose explicit limits for geopotential/height at a different pressure level.')
            low,high=map(float,item.get('limits',base.limits))
            if not np.isfinite([low,high]).all() or low>=high:raise ValueError('Choose finite, increasing plot limits.')
            if base.key in ('divergence','u','v','ertel_pv') and not low<0<high:
                raise ValueError('Signed-field scales must straddle zero.')
            specs.append(replace(base,level=level,limits=(low,high),palette=item.get('palette',base.palette)))
        domains=[tuple(item.get('domain',DOMAINS['Notebook 35 region (125–145°E, 33–47°N)'])) for item in fields]
    if event_group not in ('All', 'Vortex', 'Non-vortex', 'Unknown'):
        raise ValueError('Choose All, Vortex, Non-vortex, or Unknown for the observed category.')
    frame = browser.catalog
    if event_group != 'All':
        groups = frame.apply(lambda row: vortex_classification(row), axis=1)
        frame = frame.loc[groups.where(groups.isin(['Vortex', 'Non-vortex']), 'Unknown').eq(event_group)]
    if limit is not None:
        frame = frame.iloc[:limit]
    browser.output_dir.mkdir(parents=True, exist_ok=True)
    settings=dict(member=str(member),fields=[dict(field=s.key,level=s.level,limits=s.limits,palette=s.palette,domain=d)
                  for s,d in zip(specs,domains)])
    if event_group != 'All':
        settings['observed_event_group'] = event_group
    settings_key=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()[:16]
    progress_path = browser.output_dir / f"batch_{settings_key}" / 'batch_progress.csv'
    progress_path.parent.mkdir(parents=True,exist_ok=True)
    (progress_path.parent/'settings.json').write_text(json.dumps(settings,indent=2))
    records = []
    for _, row in frame.iterrows():
        print(f"Event {int(row.event_number)} | fixed member {member}", flush=True)
        result = {"review_key": row.review_key, "event_number": int(row.event_number), "member": str(member)}
        try:
            destination=find_completed_forecast_export(browser.output_dir/'figures',row,member,specs,domains,
                overrides=getattr(browser.archive,'overrides',{}))
            cached=destination is not None
            if not cached:
                if job_runner:
                    data=job_runner('atlas',dict(row=row.to_dict(),member=member,specs=[s.__dict__ for s in specs],
                        domains=domains,cache_dir=str(browser.cache_dir),output_dir=str(browser.output_dir/'figures')))
                    destination=Path(data['output_dir'])
                else:
                    panels = event_panels(browser.archive, browser.cache_dir, row, member, specs, domains)
                    destination = export_event(panels, row, browser.output_dir / "figures")
                    del panels
                gc.collect()
            print('  Reused saved figures; no field reads.' if cached else '  Saved figures and metadata.',flush=True)
            result.update(status="cached" if cached else "complete", output_dir=str(destination), error="")
        except Exception as error:
            result.update(status="failed", output_dir="", error=f"{type(error).__name__}: {error}")
            print(result["error"], flush=True)
        records.append(result)
        checkpoint = pd.DataFrame(records)
        temporary = progress_path.with_suffix(".tmp.csv")
        checkpoint.to_csv(temporary, index=False)
        temporary.replace(progress_path)
        # Keep the familiar latest-run path, without appending duplicate records on resume.
        latest=browser.output_dir/'batch_progress.csv';temporary=latest.with_suffix('.tmp.csv')
        checkpoint.to_csv(temporary,index=False);temporary.replace(latest)
        # This index is for later Drive-only PDF assembly, never a reason to recalculate fields.
        index=pd.DataFrame(records)
        index['overview_pdf']=index.output_dir.map(lambda value:str(Path(value)/'overview.pdf') if value else '')
        index['overview_png']=index.output_dir.map(lambda value:str(Path(value)/'overview.png') if value else '')
        index.to_csv(progress_path.parent/'figure_index.csv',index=False)
    return pd.DataFrame(records)
