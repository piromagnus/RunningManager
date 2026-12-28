# Garmin Connect activity import

RunningManager imports Garmin activities through the `garminconnect` Python API and
stores them directly in the DuckDB + Parquet ZSTD store (or legacy CSV storage).
It does not create or query GarminDB's separate SQLite databases.

## Setup (Direct In-UI Connection — No `.env` Credentials Needed)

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
