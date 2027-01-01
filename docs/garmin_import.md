# Garmin Connect activity import

RunningManager supports three ways to import data from Garmin Connect under **Settings → 🔌 Intégrations → Garmin Connect**:

1. **Official Garmin Connect Personal API (Test / Alternative — Recommended for personal use)** — 26 read-only endpoints (activities + original `.FIT` ZIPs + workouts + full health/biometrics/profile datasets), passwordless API-key auth.
2. **Classic Garmin Connect API (`garminconnect`)** — email/password + optional 2-step MFA, activity summaries & JSON timeseries.
3. **Archive Import (GDPR / FIT ZIP)** — offline import of official GDPR export ZIPs or `.fit`/`.gpx`/`.tcx` bundles.

All methods store activities directly in the DuckDB + Parquet ZSTD store (or legacy CSV storage).
RunningManager does not create or query GarminDB's separate SQLite databases.

## Option 1 — Official Garmin Connect Personal API (Test)

1. Ensure `ENCRYPTION_KEY` is set in `.env`.
2. Open **Settings → 🔌 Intégrations → Garmin Connect → 🧪 Personal API (Test — Officielle)**.
3. Click **🔑 Créer ma clé Garmin** (opens `https://connect.garmin.com/app/settings/personalApiToken`), generate a personal key (30–365 days), and paste it into RunningManager.
4. Click **✅ Connecter & vérifier la clé** — the key and its auto-refreshed 24h JWT are stored Fernet-encrypted (`garmin_personal_api.enc`, mode `0600`). No password or MFA code is needed.
5. Click **🚀 Tout synchroniser** to collect:
   - **Activities** (summary, detail JSON, linked workouts, and original `.FIT` ZIP parsed into `timeseries` with cross-provider deduplication)
   - **Account & Biometrics** (`profile_settings`, `heart_rate_zones`, `activity_types`)
   - **Health & Performance (11 range endpoints, auto-chunked)** (`daily_summaries`, `steps`, `stress`, `hydration`, `sleep_summaries`, `body_battery`, `hrv_summaries`, `vo2_max`, `weight_measurements`, `weight_goals`, `wellness_activity_summaries`)
   - **Per-day details (8 endpoints)** (`daily_sleep`, `daily_heart_rate`, `daily_hrv`, `fitness_age`, `daily_spo2`, `food_logs`, `menstrual_cycle_summary`, `menstrual_cycle_day_view`)
   - **Per-endpoint opt-out** (persisted under `DATA_DIR/raw/garmin_personal/endpoint_prefs.json`): by default `food_logs`, `menstrual_cycle_summary`, `menstrual_cycle_day_view`, and `weight_goals` are opted out, and any of the 26 endpoints can be toggled individually in the UI.
6. Collected data is stored both in the queryable `garmin_personal_daily` DuckDB/CSV table and losslessly under `DATA_DIR/raw/garmin_personal/`.

*(Optional `.env` fallback: `GARMIN_PERSONAL_API_KEY` is also recognized automatically.)*

## Option 2 — Classic In-UI Connection (`garminconnect`, No `.env` Credentials Needed)

1. Ensure `ENCRYPTION_KEY` is set in `.env` (used by Fernet to encrypt session tokens on disk).
2. Open **Settings → 🔌 Intégrations → Garmin Connect**.
3. Enter your Garmin Connect email, password, and domain (`garmin.com` or `garmin.cn`), then click **Se connecter à Garmin Connect**.
4. If Garmin requests MFA, enter the 6-digit code in the confirmation step right in the UI.
5. Once connected, your password is discarded immediately — only the Fernet-encrypted OAuth session token (`garmin_tokens.enc`, mode `0600`) is stored under `DATA_DIR`. Choose the lookback window and click **Synchroniser**, or click **Déconnecter** at any time to revoke the local token.

*(Optional legacy fallback: `GARMIN_EMAIL`, `GARMIN_PASSWORD`, `GARMIN_DOMAIN`, and `GARMIN_TOKEN_STORE` in `.env` remain supported for automated/headless runs if needed.)*

## Archive Import (GDPR / FIT ZIP)

You can also load historical Garmin activities directly without API credentials from **Settings → 🔌 Intégrations → Garmin Connect → Archive Garmin (ZIP)**:

- Supports official Garmin Connect GDPR export ZIPs (`DI_CONNECT/DI-Connect-Fitness/*_summarizedActivities.json` + nested `DI_CONNECT/DI-Connect-Uploaded-Files/*.zip` tracks) with automatic cm→m and ms→s unit conversion.
- Supports direct ZIPs of `.fit` / `.gpx` / `.tcx` (or `.gz` / nested `.zip`) track files.
- Merge-safe by Garmin `activityId`: re-importing or combining with API sync fills only missing fields/timeseries and never duplicates activities.

For activity details, Garmin's `directSpeed` values (meters/second) are converted
to the `paceKmh` field expected by RunningManager (kilometers/hour).

## Full-resolution series

The classic API returns about 2000 points per activity at most; the original FIT file has all of them. The Personal
API sync already uses it. For activities imported earlier:

```bash
python -m services.garmin_original_files --download --ids-file ids.txt  # resumable, works while the app runs
python -m services.garmin_original_files --apply                        # stop the app first
```

A stored series is only replaced by one with more points and no missing column.

## Laps and lost series

Each sync also imports laps, and downloads again the series of known activities that should have one but do
not. Both cover the synced period only. To check or repair the local data:

```bash
python -m services.data_integrity_service            # report only
python -m services.data_integrity_service --repair   # stop the app first
```
