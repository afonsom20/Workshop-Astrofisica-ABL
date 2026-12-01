# Atmosferas de exoplanetas

Streamlit site for the AstroBioLusitanos exoplanet atmospheres workshop.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Put online (Streamlit Community Cloud)

1. Create a GitHub repository and upload the contents of this folder (including `.streamlit/` and `data/`).
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**, pick the repository and set the main file to `app.py`. Under **Advanced settings**, choose Python 3.12 (the pinned pandas needs Python 3.11 or newer).
3. Optionally, pick a custom subdomain (e.g. `atmosferas-exoplanetas.streamlit.app`).

Apps on the free tier sleep after a few days without visits. Open the link shortly before the workshop to wake it up.

Package versions in `requirements.txt` are pinned to the versions the app was tested with. Upgrade them deliberately, and test before the workshop.

## Contents

- `app.py`: the app. Abundances (`ABUNDANCES`) and the planets lending decoy spectra (`DECOY_SOURCE`) are set at the top. In "Modo difícil", choosing a molecule shows it at the abundances used across the five planets, leaving out versions whose band would get stronger as the abundance decreases (the spectra come from different atmosphere models).
- `data/`: PSG transmittance spectra (`<planet>_<telescope>.txt`).
- `logo.png`: AstroBioLusitanos logo.
